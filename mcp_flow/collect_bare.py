"""Collect fresh Pi sessions using the robot-only MCP interface, not teacher plans."""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from coforobo.util import digest, load

from .bare import KINDS, MODEL, launch


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def verify(folder):
    ep = folder / 'episode'
    request = load(folder / 'request.json')
    result = load(ep / 'result.json')
    info, audit = result['info'], result['diagnosis']
    seed, n = info['seed'], info['samples']
    if (folder.name != f'seed_{seed}' or request['seed'] != seed or request['check'] or request['model'] != MODEL
            or info != load(ep / 'initial.json') or info['scope'] != 'mcp-bare-free' or info['discarded']
            or info['domain']['seed'] != seed):
        raise ValueError('Not a free Pi episode')
    check_session(folder, info, audit)
    if info['failure'] or audit['physical'] is not True or audit['failure'] or not 0 < n == audit['samples'] <= 70000:
        raise ValueError(f'Not a successful free episode: {audit}')
    return check_arrays(folder, info, audit)


def check_session(folder, info, audit):
    session, = (folder / 'sessions').glob('*.jsonl')
    calls, linked = {}, {}
    for entry in records(session):
        msg = entry.get('message', {})
        if msg.get('role') == 'assistant':
            for call in msg['content']:
                if call['type'] == 'toolCall':
                    if msg['provider'] + '/' + msg['model'] != MODEL or not call['name'].startswith('mcp__h2__'):
                        raise ValueError('Unexpected actor or tool')
                    calls[call['id']] = call
        elif msg.get('role') == 'toolResult' and msg['toolCallId'] in calls:
            try:
                response = json.loads(msg['content'][0]['text'])
                linked[response['call_id']] = (calls[msg['toolCallId']], response)
            except (ValueError, KeyError, IndexError):
                if not msg.get('isError'):
                    raise
    events = iter(records(folder / 'events.jsonl'))
    actions, seen = [], set()
    state = 'start'
    for row in events:
        key, tool, args = row['call_id'], row['tool'], row['request']
        call, actual = linked[key]
        expected = call['arguments'].copy()
        for field, cap in [('reason', 600), ('note', 1500), ('markdown', 8000)]:
            if field in expected:
                expected[field] = expected[field][:cap]
        reply = next(events, {})
        if (key in seen or reply.get('call_id') != key or call['name'] != 'mcp__h2__' + tool
                or row['state'] != state or actual != reply.get('response')
                or any(args.get(k) != v for k, v in expected.items())):
            raise ValueError('MCP request does not match the Pi session')
        seen.add(key)
        response = reply['response']
        state = response['state']
        if 'error' in response and state == row['state']:
            continue
        if tool == 'act':
            if args['kind'] not in KINDS:
                raise ValueError('Not a robot primitive')
            actions.append(args)
        elif tool == 'restart':
            actions.clear()
        elif tool == 'undo':
            actions.pop()
        elif tool == 'finish' and response.get('diagnosis') != audit:
            raise ValueError('Wrong audit')
    if state != 'closed' or not actions or set(linked) != seen:
        raise ValueError('Incomplete session')
    tick = 0
    for action, saved in zip(actions, info['actions'], strict=True):
        if saved['start_tick'] != tick or any(saved[k] != action[k] for k in ('kind', 'values', 'duration_ms')):
            raise ValueError('Unexpected action')
        tick += action['duration_ms']
        if saved['end_tick'] != tick:
            raise ValueError('Unexpected action duration')
    if tick != info['samples']:
        raise ValueError('Incomplete action trace')


def check_arrays(folder, info, audit):
    ep = folder / 'episode'
    session, = (folder / 'sessions').glob('*.jsonl')
    seed, n, actions = info['seed'], info['samples'], info['actions']
    with np.load(ep / 'world.npz') as world, np.load(ep / 'packets.npz') as packets:
        nominal = world['nominal']
        if nominal.shape != (n, 45) or not np.isfinite(nominal).all() or len(world['unscored_nominal']):
            raise ValueError('Invalid command trace')
        np.testing.assert_array_equal(nominal, packets['desired'])
    return dict(seed=seed, samples=n, actions=len(actions), undos=info['branch'], audit=audit,
                hashes={str(p.relative_to(folder)): digest(p) for p in
                        (session, folder / 'events.jsonl', ep / 'world.npz', ep / 'packets.npz', ep / 'result.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--attempts', type=int, default=0, help='Additional sessions; default only audits existing data')
    parser.add_argument('--first', type=int, default=18001000)
    parser.add_argument('--stop-after-failures', type=int, default=3, help='Pause after consecutive rejected sessions')
    args = parser.parse_args()
    if args.attempts < 0 or args.stop_after_failures < 1:
        parser.error('Invalid session budget')
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    previous = load(Path('experiments/student/split01.json'))
    used = {r['seed'] for split in previous.values() for r in split.values()}
    accepted = {}

    def inspect(folder):
        if not (folder / 'episode/result.json').is_file():
            print(folder, 'unfinished', flush=True)
            return
        try:
            row = verify(folder)
        except (ValueError, KeyError, IndexError, OSError, AssertionError) as error:
            print(folder, 'rejected:', str(error)[:300], flush=True)
            return
        if row['seed'] in used or row['seed'] in accepted:
            raise ValueError('Repeated scene')
        accepted[row['seed']] = row

    def publish():
        tmp = root / 'accepted.tmp'
        tmp.write_text(json.dumps(list(accepted.values()), indent=2, allow_nan=False))
        tmp.replace(root / 'accepted.json')
        print('Accepted:', len(accepted), '/ 100', flush=True)

    for folder in sorted(root.glob('seed_*')):
        inspect(folder)
    publish()
    seed = args.first
    os.environ['COFOROBO_COMPACT_UNDO'] = '1'
    failures = 0
    for _ in range(args.attempts):
        if len(accepted) >= 100:
            break
        if shutil.disk_usage(root).free < 8 * 2**30:
            raise RuntimeError('Less than 8 GiB free; stop before starting a new episode')
        while seed in used or (root / f'seed_{seed}').exists():
            seed += 1
        folder = root / f'seed_{seed}'
        try:
            launch(folder, seed)
        except (subprocess.SubprocessError, ValueError) as error:
            print(folder, 'launcher:', type(error).__name__, flush=True)
            if not (folder / 'episode/result.json').is_file():
                raise
        inspect(folder)
        publish()
        failures = 0 if seed in accepted else failures + 1
        if failures >= args.stop_after_failures:
            raise SystemExit('Paused: inspect rejected runs before spending more inference time')


if __name__ == '__main__':
    main()
