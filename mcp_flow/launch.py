"""Start Pi with only the simulated hand tools and an experiment-local session log."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = '''Ты управляешь только симуляцией H2 через MCP. Подними рожок за ручку левой кистью
и удержи горизонтально. Судья требует последние 1000 мс подряд: подъём более 110 мм от исходного,
наклон не более 3°, три пальца в контакте, нет опоры на коврик или вилку. Запрещённые контакты
завершают попытку. Лимит 30 с физики на эпизод. Время идёт только во время act, включая hold.
Начни с reset(state="start"). Далее копируй state из последнего ответа. Не делай параллельных
вызовов. TCP — центр между подушечками пальцев. Оси станции: X вперёд, Y влево, Z вверх.
Силы: большой, средний, указательный, ладонь (7/7/7/12 ячеек).
Ты учитель. object_pose — текущая точная поза центра корзины, не точка захвата. Локальная +X
от конца ручки к корзине, +Z из отверстия. R переводит из локальных осей в оси станции, углы ZYX.
Выбери место захвата сам. После reset и act получаешь один коллаж из четырёх синхронных ракурсов:
A сверху (+X вправо, +Y вверх), B общий вид, C профиль для высоты Z, D вдоль ручки для зазоров пальцев.
A и C без перспективы. В B и D шкалы X и Y идут по краям коврика, Z — вверх от угла. Подписи на всех
шкалах — абсолютные координаты станции в мм, шаг 10 мм. Сначала используй коллаж. Для деталей можно
выбрать отдельный ракурс через camera без хода времени, camera(view="collage") вернёт все четыре.
Используй изображения и касания, preview и review. Доступна карта глубины со стереоголовы:
camera(view="depth") показывает цветную карту (метры, чёрное — невалидно), в compute доступны depth (float32 метры, NaN invalid)
и valid, review(tick) возвращает стереопару и карту глубины. Можно писать свой Python и применять классические
алгоритмы через compute (только короткие расчёты по необходимости, без перебора и тяжёлого обучения).
Не путай оценку с измерением успеха. Изображение с перекрытым предметом может быть неоднозначно.
После каждой попытки обязательно вызови finish: укажи наблюдение, гипотезу и одно изменение для
проверки. Сравнивай с прошлыми попытками. Для проверки гипотез можно повторить сцену (retry),
для проверки устойчивости используй new. Цель разработки — три успеха подряд на разных новых сценах.
При достижении цели или исчерпании attempts_left закончи текущую попытку и вызови report.
На русском опиши результаты со ссылками на эпизоды, стратегию, ошибки, проблемы среды и что не проверено.
Не выдавай повторы одной сцены за независимые успехи. Не продолжай после отчёта.'''


def prepare(folder, attempts):
    (folder/'.pi').mkdir(parents=True)
    server = dict(command=sys.executable, args=['-m', 'mcp_flow.server'], cwd=str(ROOT), exposure='direct',
                  timeout=90, env=dict(MUJOCO_GL='egl', COFOROBO_ROBOT='h2', OPENBLAS_NUM_THREADS='1',
                                       OMP_NUM_THREADS='1', H2_RUN_DIR=str(folder), H2_ATTEMPTS=str(attempts)))
    (folder/'.pi/mcp.json').write_text(json.dumps({'mcpServers': {'h2': server}}, indent=2))
    (folder/'task.md').write_text(TASK)
    return server


def index_calls(folder):
    """Link Pi session entries to the server event log, including rejected calls."""
    with (folder/'links.jsonl').open('w') as dest:
        for path in sorted((folder/'sessions').glob('*.jsonl')):
            with path.open() as session:
                for line in session:
                    entry = json.loads(line)
                    msg = entry.get('message', {})
                    if msg.get('role') != 'toolResult' or not msg['toolName'].startswith('mcp__h2__'):
                        continue
                    try:
                        data = json.loads(msg['content'][0]['text'])
                        call_id = data['call_id']
                    except (IndexError, KeyError, TypeError, json.JSONDecodeError):
                        call_id = None  # e.g. Pi rejected the arguments before dispatch
                    print(json.dumps(dict(session=path.name, entry=entry['id'], toolCallId=msg['toolCallId'],
                                          call_id=call_id, error=msg.get('isError', False))), file=dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attempts', type=int, default=5)
    p.add_argument('--model', help='Pi provider/model with image and tool support')
    p.add_argument('--check', action='store_true', help='Pi tool discovery only, no LLM call')
    args = p.parse_args()
    if args.attempts < 1:
        p.error('Positive attempt count required')
    dest = ROOT/'out/vlm'
    dest.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix='check_' if args.check else 'run_', dir=dest))
    print(folder, flush=True)
    prepare(folder, args.attempts)
    if args.check:
        env = dict(os.environ, PI_CODING_AGENT_DIR=str(folder/'.pi'), PI_OFFLINE='1')
        subprocess.run(['pi', 'mcp', 'list'], cwd=ROOT, env=env, check=True)
        return
    cmd = ['pi', '--approve', '--no-extensions', '-e', 'builtin:mcp', '--no-skills', '--no-context-files',
           '--no-prompt-templates', '--tools', 'mcp__h2__*', '--session-dir', str(folder/'sessions'),
           '--system-prompt', 'You are a vision-based robot operator in a paused simulation.']
    if args.model:
        cmd += ['--model', args.model]
    try:
        subprocess.run([*cmd, '-p', TASK], cwd=folder, check=True)
    finally:
        index_calls(folder)


if __name__ == '__main__':
    main()
