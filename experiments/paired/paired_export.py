"""Export only verified complete RGB-select + IK episodes. Group both sides of each reset."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_data import write_cache
from experiments.common.cell_teacher import save
from experiments.paired.paired_policy import Policy
from experiments.paired.paired_scene import PREFIX
from experiments.common.press_cell import Station
from experiments.spatial.spatial_index import geometry


def export(root, number):
    src = root/f'full{number}'
    output = root/'cycles'/str(number)

    def read(name):
        return json.loads((src/(name+'.json')).read_text())

    meta, score, replay = read('initial'), read('result'), read('replay')
    cfg = Station.from_record(meta['domain'])
    source = meta['operator']
    if (source['source'] != 'paired-rgb-then-held-ik' or source['actor'] != digest(root/'actor.npz') or
            not score['success'] or not replay['success'] or score['hold']['gaps_ms'] or
            replay['steps'] != score['samples'] or max(replay['max_errors'].values()) > 1e-8 or
            geometry(read('shell'), read('clearance'))):
        raise ValueError('Not a verified transfer')
    with np.load(src/'input.npz') as data:
        logits = Policy(root/'actor.npz').logits(data['state'], data['rgb'])
        np.testing.assert_allclose(logits, data['logits'], atol=1e-5, rtol=1e-5)
    action = int(logits.argmax())
    if action != source['action']:
        raise ValueError('Changed decision')
    bank = np.load(root/'bank.npz')['goals']
    with np.load(src/'telemetry.npz') as sensors, np.load(src/'world.npz') as w:
        desired = sensors['desired']
        np.testing.assert_array_equal(desired[PREFIX:PREFIX+len(bank[action])], bank[action])
        if len(desired) != score['samples'] or np.max(abs(np.diff(desired, axis=0))) > .004:
            raise ValueError('Invalid targets')
        # Cross-check against the paired trial, including the actual pre-contact movement.
        trial = root/'test'/f'{number//2:02d}'/f'{number%2}_live.npz'
        with np.load(trial) as original:
            np.testing.assert_array_equal(w['qpos'][:PREFIX+len(bank[action])], original['qpos'])
    output.mkdir(exist_ok=False, parents=True)
    receipt = dict(inputs={k: digest(src/k) for k in ('initial.json', 'result.json', 'world.npz', 'telemetry.npz',
                                                       'input.npz', 'replay.json', 'shell.json', 'clearance.json')},
                   steps=replay['steps'], errors=replay['max_errors'], motor_choice=action)
    save(output/'audit.json', receipt)
    report = write_cache(src, output/'il', cfg, source['source'], digest(output/'audit.json'))
    print(number, report['samples'], report['decisions'], report['stereo'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('number', type=int)
    args = p.parse_args()
    export(args.root, args.number)
