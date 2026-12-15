"""Pi operator for the full native station. One server, one reset, no filesystem tools."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import cv2
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult

from coforobo.env.cell import Domain
from coforobo.rendering import Eyes, SurfaceView
from coforobo.teacher.core import Teacher
from coforobo.util import save

from .launch import ROOT, index_calls
from .server import Lab
from .views import InspectionCamera, object_pose

MODEL = 'router/gpt-6.3-astra'
TASK = '''Ты оператор-учитель одного физического эксперимента H2 через MCP. Только симуляция.
Вызови reset(state="start"). Смотри на изображения и обратную связь. Копируй точный state в act,
строго последовательно, дождись результата. Каждый act исполняет одну параметризованную IK-траекторию.
Выбирай параметр сам, коротко обоснуй по наблюдению в reason. Цель: устойчивое удержание рожка,
полная доза, минимум потерь, выравнивание кофе, ровное нажатие, возврат темпера.
Следующий доступный блок и диапазон указаны в next. pickup: множитель длительности сжатия,
1 = 950 мс. grind: дополнительная выдержка на вилке в мс (помол автоматически 3.5 с,
лишняя задержка нежелательна). level: радиус пяти кругов в мм, знак задаёт направление,
0 пропускает распределение. В пилотах 0.8 мм не помогло, 1.55–1.8 мм снижали неровность,
выше 2 мм теряли кофе. Сравни высоты и потери; выбирай также направление. tamp: скорость
подхода в мм/с (10–12 хорошо работало на пилоте). release: целевая средняя доля осадки в модели, при достижении торможение
и вертикальное извлечение; итог должен быть >=0.90. Резкие движения опасны попаданием в обод.
В done или failed обязательно вызови finish(state,note), честно укажи недостатки и закончи.
Один эпизод, никаких повторов. Не считай вызов команды доказательством успеха.'''
OPTIONS = dict(pickup=[.9, 1.15], grind=[0, 600], level=[-4, 4], tamp=[7, 15], release=[.85, .97])


class Operator(Lab):
    def __init__(self, path, seed):
        super().__init__(path, budget=1)
        self.seed = seed
        self.teacher = self.eyes = self.camera = None
        self.closed = False

    @property
    def state(self):
        if self.closed:
            return 'closed'
        if self.teacher is None:
            return 'start'
        return f'{self.seed}:{self.teacher.tick}:{self.teacher.stage}'

    def dispatch(self, tool, state, **args):
        if self.closed or state != self.state:
            raise ValueError('Stale or closed episode')
        if tool == 'reset':
            if self.number:
                raise ValueError('No retries')
            self.number = 1
            self.teacher = Teacher(Domain.draw(self.seed))
            self.eyes = Eyes(self.teacher.model)
        elif self.teacher is None:
            raise ValueError('Reset first')
        elif tool == 'act':
            self.teacher.act(args['kind'], args['value'])
        elif tool == 'finish':
            self.closed = True
            result = self.teacher.record(self.path/'episode', 'pi-mcp-ik')
            save(self.path/'note.json', dict(note=args['note'], result=result))
            return result, []
        else:
            raise ValueError('Unknown action')
        t = self.teacher
        c, b = t.cell, t.bed
        pair = self.eyes.frame(c.data.qpos, b.surface(), c.dose, t.tick)
        if self.camera is None:
            self.camera = InspectionCamera(c.model, self.eyes.data)
            self.camera.renderer = SurfaceView(self.camera.renderer)
        self.camera.renderer.set(c.model, b.surface(), c.dose, t.tick)
        _, visible, _ = self.camera.render(self.eyes.data, pair, tick=t.tick)
        # External inspection and simulator measurements are privileged labels, never student inputs.
        height = b.surface()*1000
        info = dict(next=t.stage, bounds=OPTIONS.get(t.stage), failure=t.error,
                    basket=object_pose(c.model, self.eyes.data), tamper_mm=(c.data.qpos[60:63]*1000).round(2).tolist(),
                    dose_fraction=c.dose, lost_percent=round(100*b.lost, 4),
                    profile_mm=(b.initial*1000).round(2).tolist(), std_mm=round(float(height.std()), 3),
                    touch_N=c.bus.last_touch[:, :21].reshape(2, 3, 7).sum(2).round(2).tolist())
        return info, [cv2.resize(visible, (784, 560), interpolation=cv2.INTER_AREA), pair.rgb[0]]

    def close(self):
        if self.camera:
            self.camera.renderer.close()
        if self.eyes:
            self.eyes.close()
        if self.teacher and not self.closed:
            self.teacher.record(self.path/'aborted', 'pi-aborted')


def serve(folder, seed):
    lab = Operator(folder, seed)
    server = FastMCP('H2 barista', log_level='WARNING')

    @server.tool()
    async def reset(state: str) -> CallToolResult:
        """One reset only, use state=start. Returns inspection collage and current left eye."""
        return lab.call('reset', dict(state=state))

    @server.tool()
    async def act(state: str, kind: Literal['pickup', 'grind', 'level', 'tamp', 'release'],
                  value: float, reason: str) -> CallToolResult:
        """Execute next block exactly once. Use previous state, next and parameter bounds."""
        return lab.call('act', dict(state=state, kind=kind, value=value, reason=reason[:600]))

    @server.tool()
    async def finish(state: str, note: str) -> CallToolResult:
        """Finalize and obtain measured result, also for failed attempts."""
        return lab.call('finish', dict(state=state, note=note[:1500]))

    try:
        server.run(transport='stdio')
    finally:
        lab.close()


def launch(folder, seed, check=False, *, module='mcp_flow.cell', task=TASK):
    folder = folder.resolve()
    folder.mkdir(exist_ok=False, parents=True)
    (folder/'.pi').mkdir()
    server = dict(command=sys.executable, args=['-m', module, str(folder), str(seed), '--serve'],
                  cwd=str(ROOT), exposure='direct', timeout=300,
                  env=dict(MUJOCO_GL='egl', COFOROBO_ROBOT='h2', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
    save(folder/'.pi/mcp.json', dict(mcpServers={'h2': server}))
    save(folder/'request.json', dict(seed=seed, model=MODEL, thinking='low', check=check))
    (folder/'task.md').write_text(task)
    if check:
        subprocess.run(['pi', 'mcp', 'list'], cwd=ROOT, check=True,
                       env=dict(os.environ, PI_CODING_AGENT_DIR=str(folder/'.pi'), PI_OFFLINE='1'))
        return
    cmd = ['pi', '--approve', '--no-extensions', '-e', 'builtin:mcp', '--no-skills', '--no-context-files',
           '--no-prompt-templates', '--tools', 'mcp__h2__*', '--session-dir', str(folder/'sessions'),
           '--system-prompt', 'Operate one local simulated H2 using only h2 MCP tools. No parallel actions.',
           '--model', MODEL, '--thinking', 'low', '-p', task]
    discovery = Path.home()/'.pi/agent/extensions/router-autodiscovery.ts'
    if discovery.is_file():
        cmd[2:2] = ['-e', str(discovery)]
    try:
        subprocess.run(cmd, cwd=folder, check=True, timeout=900)
    finally:
        index_calls(folder)
    if not (folder/'note.json').exists():
        raise ValueError('Pi session incomplete')
    print(json.loads((folder/'note.json').read_text())['result'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.serve:
        serve(args.folder, args.seed)
    else:
        launch(args.folder, args.seed, args.check)
