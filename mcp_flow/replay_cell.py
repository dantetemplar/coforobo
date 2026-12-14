"""Re-simulate Pi's logged choices on a new plant. Not a new live Pi decision."""
import argparse
import json
from pathlib import Path

from experiments.common.cell import Domain
from experiments.common.cell_teacher import Teacher
from experiments.common.audit_cell import verify_pi


def replay(folder, output):
    if output.parent.resolve() != folder.resolve() or output.exists():
        raise ValueError('Use a new child directory within the recorded session')
    request = json.loads((folder/'request.json').read_text())
    events = [json.loads(row) for row in (folder/'events.jsonl').read_text().splitlines()]
    actions = [[e['request']['kind'], e['request']['value']] for e in events if e.get('tool') == 'act']
    if len(actions) != 5 or not any(e.get('tool') == 'finish' for e in events):
        raise ValueError('Incomplete operator decisions')
    verify_pi(output, dict(actions=actions))
    teacher = Teacher(Domain.draw(request['seed']))
    for kind, value in actions:
        teacher.act(kind, value)
        if teacher.error:
            break
    return teacher.record(output, 'pi-decision-replay')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    result = replay(args.folder, args.output)
    print(result)
    raise SystemExit(0 if result['eligible'] else 1)
