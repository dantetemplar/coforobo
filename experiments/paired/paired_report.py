"""Join the controlled trials, held-out challenges and reusable imitation shards."""
import argparse
import json
from pathlib import Path

import av
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.paired.paired_scene import N
from experiments.paired.regrasp_study import TRAIN


def read(p):
    return json.loads(p.read_text())


def report(root):
    checked = read(root/'checked.json')
    fit = read(root/'fit.json')
    pairs = checked['visual_pairs']
    if len(pairs) != N//2 or not all(p['prefix_equal'] for p in pairs):
        raise ValueError('Missing paired evidence')
    poses = []
    for i in range(N//2):
        a, b = [read(root/key/f'{i:02d}/results.json') for key in ('test', 'edge')]
        if a['policy'] != b['policy'] or digest(root/'actor.npz') != b['policy'] or a['seed'] == b['seed']:
            raise ValueError('Different model or repeated seed')
        poses.extend(b['cases'])
    recovery = []
    for route in TRAIN:
        cache = root/'regrip/train'/str(route)
        review = read(cache/'audit.json')
        if digest(cache/'data.npz') != review['sha256']:
            raise ValueError('Changed recovery data')
        with np.load(cache/'data.npz') as data:
            k = len(review['records'])
            if data['sensors'].shape != (k, 20, 54) or len(data['labels']) != k or data['desired'].shape[1] != 45:
                raise ValueError('Bad recovery example')
            np.testing.assert_array_equal(np.diff(data['offsets']), [r['samples'] for r in review['records']])
            if data['offsets'][-1] != len(data['desired']):
                raise ValueError('Unmarked tail')
        recovery.append(dict(path=str(cache.relative_to(root)/'data.npz'), **review))
    cycles = []
    for i in (0, 1, 4, 5):
        cache = root/'cycles'/str(i)
        folder = root/f'full{i}'
        audit = read(cache/'audit.json')
        ready = read(cache/'il/ready.json')
        if (ready['sha256'] != digest(cache/'il/data.npz') or ready['audit'] != digest(cache/'audit.json')
                or any(digest(folder/k) != value for k, value in audit['inputs'].items())):
            raise ValueError('Full replay or cache mismatch')
        result = read(folder/'result.json')
        meta = read(folder/'initial.json')
        cycles.append(dict(path=str(cache.relative_to(root)/'il/data.npz'), group=i//2,
                           role='transfer-evaluation', pose=meta['domain']['pose'][:3], target=meta['placement'][:3],
                           success=result['success'], peak_N=result['peak_N'], hold=result['hold'],
                           max_error=max(audit['errors'].values()),
                           **{k: ready[k] for k in ('stereo', 'decisions', 'samples', 'sha256')}))
    movies = {}
    for name, samples in [('vision.mp4', 6750), ('slip.mp4', 8840), ('full0/cycle.mp4', cycles[0]['samples'])]:
        with av.open(str(root/name)) as f:
            stream = f.streams.video[0]
            pts = [float(frame.time) for frame in f.decode(stream)]
            np.testing.assert_allclose(pts, np.arange(0, samples, 40)/1000.)
            movies[name] = dict(frames=len(pts), fps=float(stream.average_rate), codec=stream.codec_context.name)
    changed = [abs(r['cases'][0]['shift_mm']) for r in checked['stress'] if r['sign']]
    return dict(visual_fit=fit, physical_lifts=checked['lift'], jitter_x4_lifts=sum(r['success'] for r in poses),
                jitter_x4_n=len(poses), quiet_then_displaced=checked['quiet_then_slip'],
                shift_range_mm=[min(changed), max(changed)], videos=movies,
                recovery_data=recovery, cycles=cycles, cycle_totals={k: sum(c[k] for c in cycles)
                                                                    for k in ('samples', 'stereo', 'decisions')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = report(args.root)
    path = args.root/'report.json'
    if args.check:
        if read(path) != result:
            raise ValueError('Report mismatch')
    else:
        save(path, result)
    print(result['physical_lifts'], result['quiet_then_displaced'], result['cycle_totals'], result['videos'])
