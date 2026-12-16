"""Single-use, vision-guided Pi/MCP waypoint sessions for the held-press scene."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult
from scipy.spatial.transform import Rotation

from coforobo.rendering import Eyes, SurfaceView
from coforobo.util import save

from .cell import MODEL, launch
from .server import Lab
from .spatial_teacher import TCP, VERSION, Spatial, tcp
from .views import InspectionCamera, object_pose

TASK = '''Ты оператор-учитель одного физического эксперимента H2 в MuJoCo. Можешь работать только через h2 MCP.
Вызови reset(state="start"). Далее строго последовательно, дождись ответов и копируй state. Не повторяй эпизод.
Выбирай пространственные пути САМ по изображениям, позам и контактам. Управляешь в осях станции X вперёд, Y влево, Z вверх.
В каждом ответе next — следующее действие. Трижды нужен steer: left (подвод левой к рожку), right (правой к темперу),
transfer (перенос поднятого темпера). points — список из 1–3 промежуточных точек [u,dx,dy,dz,rx,ry,rz] относительно
базовой кривой TCP. u между .15 и .85, строго по возрастанию, интервал >=.15. Сдвиги в мм и вектор поворота в градусах.
Начало и конец стыкуются автоматически. На подводе разумны 5–16 мм и 1–4°, обходи препятствия с запасом.
На transfer только умеренные изменения: до 6 мм, dz>=0, вращения <=1°, не задень запястья. Учитывай различия сцен.
Можно предварительно проверить путь через preview, это только IK и точки, не предсказание результата. При отказе IK
до движения уменьши отклонения. Не менять физику. Не используй параллельные запросы.
На остальных шагах вызывай advance с values: pickup [] (спуск и хват), grind [] (помол и возврат),
place [x,y,yaw,радиус] выбирай положение на коврике x 412..418, y 47..53 мм, yaw ручка→корзина -12..-8°, радиус
распределения 1.4..1.8 мм (базовый ориентир 415,50,-10,1.65). take [yaw] — хват темпера, yaw правой кисти 53..57°.
press [] — нажим ладонью до замедления и возврат, левая рука не разжимается.
Перед pickup, take и press можно до двух раз на шаг выполнить trim в 6D с новой обратной связью. Это настоящее
движение, не виртуальная правка. Уточни подход, если есть смещение; избегай бессмысленных колебаний. Перед press
сделай малую коррекцию по basket_minus_foot_mm (только XY) и tilt_fix_deg, компенсируй 60–85% измеренного отклонения,
если оно заметно; сравни с новым наблюдением, не пытайся прижать через trim. Для малого остатка есть локальный регулятор.
Один вызов — одно действие. Коротко опиши назначение движения в note. В done или failed обязательно finish(state,note)
и закончи. Лимит 18 вызовов до finish. Не считай успешный вызов доказательством выполнения задачи.'''


def exploration(seed):
    # Deliberately different valid approach families. The agent, not the server,
    # sets the actual endpoint, observes the result, and issues a new correction.
    directions = ['+X и +Y', '−X и +Y', '+X и −Y', '−X и −Y']
    extra = f'''
Дополнительный эксперимент: отработка промежуточного выравнивания до спуска.
На left и right вместо автоматического стыка разрешена последняя точка u=1.0, она сохраняет сдвиг над инструментом.
Выбери сам две внутренние точки и конечную точку над инструментом. Для left подойди с направления
{directions[seed % 4]}, для right с направления {directions[(seed+2) % 4]}. Конечный сдвиг по XY 3–5 мм, dz 0–3 мм,
поворот вокруг Z до 2°. Ориентируйся на сцену, не повторяй один и тот же профиль для обеих рук.
Следующим вызовом trim перед pickup и take скорректируй реально измеренную ошибку hover_fix (6 чисел,
уже с нужным знаком) за 350–550 мс. Сравни ошибку до и после. После коррекции продолжай. На transfer
конечная точка u=1 НЕ разрешена. Это упражнение в свободном пространстве, не толчок и не отказ приводов.'''
    return TASK+extra


def poses(d):
    result = {}
    for side in TCP:
        pos, rot = tcp(d, side, TCP[side])
        result[side] = dict(tcp_mm=(1000*pos).round(2).tolist(),
                            R=rot.round(4).tolist())
    return result


def alignment(d):
    t, b = d.body('tamper'), d.body('basket')
    rot = np.cross(t.xmat.reshape(3, 3)[:, 2], b.xmat.reshape(3, 3)[:, 2])
    return dict(basket_minus_foot_mm=((b.xpos-t.xpos)*1000).round(4).tolist(),
                tilt_fix_deg=np.degrees(rot).round(4).tolist())


def path_info(t, side, block):
    data = mj.MjData(t.model)
    rows = []
    for u in (.25, .5, .75, 1.):
        data.qpos[:] = block[round(u*(len(block)-1))]
        mj.mj_kinematics(t.model, data)
        pos, r = tcp(data, side, TCP[side])
        rows.append([u, *(pos*1000).round(2).tolist(), *Rotation.from_matrix(r).as_rotvec(degrees=True).round(2).tolist()])
    return rows


class Operator(Lab):
    def __init__(self, path, seed):
        super().__init__(path, budget=1)
        self.seed = seed
        self.t = self.eyes = self.camera = None
        self.closed = False

    @property
    def state(self):
        if self.closed:
            return 'closed'
        return 'start' if self.t is None else f'{self.seed}:{self.t.tick}:{self.t.stage}'

    def observe(self):
        t = self.t
        c, b = t.cell, t.bed
        height = b.surface()
        pair = self.eyes.frame(c.data.qpos, height, c.dose, t.tick, b.particles())
        d = self.eyes.data
        if self.camera is None:
            self.camera = InspectionCamera(t.model, d)
            self.camera.renderer = SurfaceView(self.camera.renderer)
        self.camera.renderer.set(t.model, height, c.dose, t.tick, b.particles())
        _, visible, _ = self.camera.render(d, pair, tick=t.tick)
        info = dict(next=t.stage, failure=t.error, wrists=poses(d), basket=object_pose(t.model, d),
                    tamper_mm=(d.body('tamper').xpos*1000).round(2).tolist(),
                    touch_N=c.bus.last_touch[:, :21].reshape(2, 3, 7).sum(2).round(2).tolist(),
                    palm_N=c.bus.last_touch[:, 21:].sum(1).round(2).tolist(), dose=c.dose,
                    spill_pct=round(100*b.lost, 4), std_mm=round(float(height.std()*1000), 3))
        if t.stage in ('left', 'right'):
            info['nominal_tcp'] = path_info(t, t.stage, t.pending)
        if t.stage == 'transfer':
            t.plan_transfer(*t.grip[5:])
            info['nominal_tcp'] = path_info(t, 'right', t.carry)
        if t.stage in ('pickup', 'take'):
            info['hover_fix'] = t.hover_error(d).round(4).tolist()
        if t.stage == 'press':
            info.update(alignment(d))
        return info, [cv2.resize(visible, (784, 560), interpolation=cv2.INTER_AREA), pair.rgb[0]]

    def dispatch(self, tool, state, **args):
        if self.closed or state != self.state:
            raise ValueError('Stale or closed episode')
        if self.calls > 18 and tool != 'finish':
            raise ValueError('Budget exhausted: finish now')
        t = self.t
        if tool == 'reset' and t is None:
            self.number = 1
            self.t = Spatial(self.seed)
            self.eyes = Eyes(self.t.model)
            return self.observe()
        if not t:
            raise ValueError('Reset first')
        if tool == 'finish':
            self.closed = True
            result = t.record_episode(self.path/'episode', 'astra-live')
            save(self.path/'note.json', dict(note=args['note'], result=result))
            return result, []
        if t.stage in ('done', 'failed'):
            raise ValueError('Terminal: finish only')
        if tool == 'preview':
            block = t.plan(args['points'])
            side = 'left' if t.stage == 'left' else 'right'
            return dict(next=t.stage, planned_tcp=path_info(t, side, block), physics_advanced=False), []
        start = t.tick
        action = dict(tool=tool, state=state, **args)
        try:
            if tool == 'steer':
                t.steer(args['points'])
            elif tool == 'trim':
                t.trim(args['pose'], args['ms'])
            elif tool == 'advance':
                t.advance(args['values'])
            else:
                raise ValueError('Invalid operation')
        except (ValueError, RuntimeError, FloatingPointError) as error:
            if t.tick == start and isinstance(error, ValueError):
                raise
            t.error, t.stage = str(error), 'failed'
        t.actions.append(dict(action=action, start=start, end=t.tick))
        return self.observe()

    def close(self):
        if self.camera:
            self.camera.renderer.close()
        if self.eyes:
            self.eyes.close()
        if self.t and not self.closed:
            self.t.record_episode(self.path/'aborted', 'astra-incomplete')


def serve(folder, seed):
    op = Operator(folder, seed)
    mcp = FastMCP('H2 spatial teacher', log_level='WARNING')

    @mcp.tool()
    async def reset(state: str) -> CallToolResult:
        """One reset only, use state=start. Privileged inspection views; copy state to next action."""
        return op.call('reset', dict(state=state))

    @mcp.tool()
    async def preview(state: str, points: list[list[float]]) -> CallToolResult:
        """Dry IK for steer, does not step physics; rows: fraction, xyz mm, rotation vector degrees."""
        return op.call('preview', dict(state=state, points=points))

    @mcp.tool()
    async def steer(state: str, points: list[list[float]], note: str) -> CallToolResult:
        """Move through 1..3 internal [u,dx,dy,dz,rx,ry,rz] knots (mm, degrees). For left/right/transfer."""
        return op.call('steer', dict(state=state, points=points, note=note))

    @mcp.tool()
    async def trim(state: str, pose: list[float], ms: int, note: str) -> CallToolResult:
        """Relative [dx,dy,dz,rx,ry,rz] in 200..700 ms. Before pickup/take: ±8 mm, ±3°, press: ±1.5/1.5/1 mm, ±1/1/.5°."""
        return op.call('trim', dict(state=state, pose=pose, ms=ms, note=note))

    @mcp.tool()
    async def advance(state: str, values: list[float], note: str) -> CallToolResult:
        """Execute next skill: pickup [], grind [], place [x,y,yaw,radius], take [yaw], press []."""
        return op.call('advance', dict(state=state, values=values, note=note))

    @mcp.tool()
    async def finish(state: str, note: str) -> CallToolResult:
        """Finalize once, even for failed episodes."""
        return op.call('finish', dict(state=state, note=note))

    try:
        mcp.run(transport='stdio')
    finally:
        op.close()


def verify(folder, info):
    op = info['operator']
    if op['version'] != VERSION or op['source'] != 'astra-live':
        raise ValueError('Unknown operator')
    sessions = list((folder.parent/'sessions').glob('*.jsonl'))
    if len(sessions) != 1:
        raise ValueError('Expected one operator session')
    rows = [json.loads(line) for line in sessions[0].read_text().splitlines()]
    decisions = [r['message'] for r in rows if r.get('message', {}).get('role') == 'assistant']
    if (not decisions or any(m['provider']+'/'+m['model'] != MODEL for m in decisions) or
            {r['thinkingLevel'] for r in rows if r['type'] == 'thinking_level_change'} != {'low'}):
        raise ValueError('Unverified Pi model')
    calls = {c['id']: c for m in decisions for c in m['content'] if c['type'] == 'toolCall'}
    events = [json.loads(line) for line in (folder.parent/'events.jsonl').read_text().splitlines()]
    links = [json.loads(line) for line in (folder.parent/'links.jsonl').read_text().splitlines()]
    ids = {x['call_id']: x['toolCallId'] for x in links if not x['error']}
    accepted = []
    for e in events:
        if e['call_id'] not in ids or e.get('tool') not in ('steer', 'advance', 'trim'):
            continue
        call = calls[ids[e['call_id']]]
        if call['name'] != 'mcp__h2__'+e['tool'] or e['request'] != call['arguments']:
            raise ValueError('MCP request does not match model action')
        accepted.append(dict(tool=e['tool'], **e['request']))
    if accepted != [a['action'] for a in op['actions']] or len(op['routes']) != 3:
        raise ValueError('Session does not explain the episode')
    return dict(source=op['source'], model=MODEL, thinking='low', actions=len(accepted))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--explore', action='store_true', help='Request extra off-axis hover and realignment practice')
    args = parser.parse_args()
    if args.serve:
        serve(args.folder, args.seed)
    else:
        task = exploration(args.seed) if args.explore else TASK
        launch(args.folder, args.seed, args.check, module='mcp_flow.spatial', task=task)
