"""Publish verified full episodes. Keep development, rejected and earlier material revisions out."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.common.audit_cell import digest, restore_domain
from experiments.common.cell import VERSION
from experiments.common.cell_data import Episode, CHANNELS
from experiments.common.cell_teacher import save
from experiments.common.dex3 import MAX_N


def first_touch(log):
    """Independent face-plane vs visible grid on the first step with a compressive force."""
    from experiments.common.bed import POINTS
    t = np.flatnonzero(log['tamp_n'] > 0)[0]
    q = log['qpos'][t]
    basket = Rotation.from_quat(q[[57, 58, 59, 56]])
    tool = Rotation.from_quat(q[[64, 65, 66, 63]])
    grid = np.column_stack((POINTS*.954, log['fields'][t//100]))
    local = tool.inv().apply(basket.apply(grid)+q[53:56]-q[60:63])
    return float(local[np.linalg.norm(local[:, :2], axis=1) < .0286, 2].max()*1000)


def inspect(folder, cache, info):
    receipt = json.loads((folder/'audit.json').read_text())
    ready = json.loads((cache/'ready.json').read_text())
    domain = restore_domain(info)
    if ready['audit'] != digest(folder/'audit.json') or ready['sha256'] != digest(cache/'data.npz'):
        raise ValueError('Cache receipt mismatch')
    for key in ('world.npz', 'result.json', 'telemetry.npz'):
        if receipt['inputs'][key] != digest(folder/key):
            raise ValueError('Changed evidence')
    data = Episode(cache/'data.npz')
    with np.load(folder/'world.npz') as world, np.load(folder/'telemetry.npz') as records:
        np.testing.assert_array_equal(data.desired, records['desired'].astype('f'))
        if not (len(data.desired) == ready['samples'] == receipt['steps'] == info['samples']
                and data.channels.shape == (ready['samples'], 221) and len(data) == ready['decisions']):
            raise ValueError('Channel or timing mismatch')
        if (data.rgb_lag, data.lag) != (domain.rgb_lag_ms, domain.lag_ms):
            raise ValueError('Delay mismatch')
        # Compare against a separately indexed observation/target pair including the padded tail.
        for i in [0, len(data)//2, len(data)-1]:
            obs, y, mask = data.sample(i)
            if set(obs) != {'rgb', 'sensors', 'previous'} or obs['rgb'].shape != (2, 448, 544, 3):
                raise ValueError('Observation contract changed')
            t = i*100+domain.rgb_lag_ms
            np.testing.assert_array_equal(obs['previous'], data.desired[t-1])
            np.testing.assert_array_equal(obs['sensors'][-1], data.channels[t-domain.lag_ms])
            np.testing.assert_array_equal(y[mask], data.desired[t:t+600:20])
        onset = first_touch(world)
        saturated = int((records['touch'][:, 1] >= MAX_N).any(1).sum())
        max_force = float(world['right_n'].sum(1).max())
        tags = []
        if info['environment'] == VERSION and abs(onset) > .25:
            tags.append('Check surface onset')
        clearance = None
        if info['environment'] != VERSION:
            tags.append('Previous material, not for full-cycle training')
        else:
            clearance = json.loads((folder/'clearance.json').read_text())
            if (clearance['intersections'] or clearance['stride_ms'] > 100 or
                    clearance['samples'] != len(range(0, len(data.desired), clearance['stride_ms']))):
                tags.append('Check mesh intersections')
            if ready.get('codec') != 'JPEG Q96 4:4:4':
                tags.append('Check stereo codec')
    if not set(CHANNELS) == {'q', 'dq', 'tau', 'imu', 'touch'} or not info['eligible']:
        raise ValueError('Ineligible observation channels or episode')
    return dict(seed=domain.seed, stress=bool(domain.pulse), samples=ready['samples'], stereo=ready['stereo'],
                decisions=len(data), source=info['source'], version=info['environment'], data_sha256=ready['sha256'],
                replay_delta=max(receipt['errors'].values()), shell={s: receipt['shell'][s] for s in ('left', 'right')},
                first_contact_overlap_mm=onset, saturated_right_ms=saturated, peak_right_sum_N=max_force,
                mesh_audit=clearance,
                mean_compaction=info['mean_fraction'], distribution=info['distribution'], spill=info['spill_fraction'],
                reseated='reseat' in info['stages'], pi=receipt['pi'], tags=tags)


def index(root, validation):
    records, accepted, other = {}, [], []
    for base in ['pilot', 'batch']:
        for path in sorted((root/base).rglob('result.json')):
            info = json.loads(path.read_text())
            folder = path.parent
            name = str(folder.relative_to(root))
            if not (folder/'audit.json').exists():
                other.append(dict(path=name, failure=info.get('failure'), review=info.get('review'),
                                  audited=False, status=info['status']))
                continue
            key = digest(folder/'audit.json')
            if key in records:
                raise ValueError('Duplicate evidence')
            records[key] = (folder, info)
    for path in sorted((root/'il').glob('*/ready.json')):
        ready = json.loads(path.read_text())
        folder, info = records.pop(ready['audit'])
        row = inspect(folder, path.parent, info)
        row.update(episode=str(folder.relative_to(root)), file=str((path.parent/'data.npz').relative_to(root)))
        if row['tags']:
            other.append(row)
        else:
            row['split'] = 'validation' if row['seed'] in validation else 'train'
            accepted.append(row)
    if records:
        raise ValueError('Missing IL export')
    if len({x['seed'] for x in accepted}) != len(accepted):
        raise ValueError('Duplicate seed: group matched trials before publication')
    for folder in sorted((root/'batch').glob('pi*')):
        if not (folder/'note.json').exists():
            other.append(dict(path=str(folder.relative_to(root)), failure='Incomplete live Pi finalization'))
    totals = {k: sum(row[k] for row in accepted) for k in ('samples', 'stereo', 'decisions')}
    return dict(version=VERSION, totals=totals, episodes=accepted, excluded=other)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validation', nargs='+', type=int, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = index(args.root, set(args.validation))
    path = args.root/'index.json'
    if args.check:
        if result != json.loads(path.read_text()):
            raise ValueError('Index changed')
    else:
        save(path, result)
    print(len(result['episodes']), result['totals'])
