"""Re-check one screened development success in its full cohort, not a promotion gate."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import av
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.press_cell import Station
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load,inspect


def movie(folder,name,steps):
    info = load(folder/(name+'.json'))
    path = folder/(name+'.mp4')
    if info['fps']!=25 or info['steps']!=steps or (name=='cycle' and info['first_ms']!=0):
        raise ValueError('Different duration')
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if stream.average_rate!=25:
            raise ValueError('Different playback rate')
        pts = [float(f.pts*f.time_base) for f in video.decode(stream)]
    expected = len(range(info['first_ms'],steps,40))
    np.testing.assert_allclose(pts,np.arange(expected)*.04,atol=1.e-8,rtol=0.)
    return dict(frames=expected,fps=25,sha256=digest(path))


def preflight(root,plan,review,index):
    """Original sparse screen and replays only. Not a complete receipt."""
    spec,cohort = load(plan),load(review)
    if digest(plan)!=cohort['plan'] or not spec['no_retries'] or len(spec['seeds'])!=len(cohort['records']):
        raise ValueError('Invalid cohort')
    if [r['seed'] for r in cohort['records']]!=spec['seeds'] or len(set(spec['seeds']))!=len(spec['seeds']):
        raise ValueError('Unmatched resets')
    folder = root/(spec['name']+str(index))
    meta = load(folder/'initial.json')
    cfg = Station.draw(spec['seeds'][index])
    if json.loads(json.dumps(asdict(cfg)))!=meta['domain']:
        raise ValueError('Altered domain')
    paths = dict(actor=root/spec['version']/'actor.pt',visual=root/spec.get('visual','visual1')/'visual.npz',
                 hand=root/spec['hand']/'hand.pt',wrist=root/spec['wrist']/'wrist.pt')
    weights = {k:digest(path) for k,path in paths.items()}
    if any(v!=meta[k] for k,v in weights.items()):
        raise ValueError('Different weights')
    row = inspect(folder)
    if row!=cohort['records'][index] or not row['success']:
        raise ValueError('Different physical score')
    steps = row['samples']
    actor = load(folder/'actor_replay.json')
    hand = load(folder/'hands_replay.json')
    physics = load(folder/'physics.json')
    if (actor['max_error_rad']!=0. or actor['frames']!=600 or actor['commands']!=60000 or
            steps!=60000+cfg.rgb_lag_ms or hand['samples']!=steps or physics['steps']!=steps or
            hand['max_error']!=0. or max(physics['max_errors'].values())!=0. or
            hand['packet_hash']!=digest(folder/'packets.npz') or physics['world']!=row['hash']):
        raise ValueError('Unconfirmed replay')
    station = load(folder/'clearance.json')
    wrists = load(folder/'hand_distance.json')
    if (station['intersections'] or station['stride_ms']>100 or station['samples']!=len(range(0,steps,100))
            or wrists['min_mm']<=0. or wrists['period_ms']>50 or wrists['meshes']!=[11,11]):
        raise ValueError('Missing or failed screen')
    shell = load(folder/'shell.json')
    contacts = shell['contacts']
    if min(shell['samples'])>5000 or max(shell['samples'])<55000:
        raise ValueError('No early or late mesh screen')
    for side in ('left','right'):
        loaded = [r for r in contacts if r['side']==side and r['normal_N']>.5]
        if not loaded or any(not np.isfinite([r['inside_mm'],r['gap_mm']]).all() or
                             r['inside_mm']>PROTOCOL['max_loaded_overlap_mm'] or
                             r['gap_mm']>PROTOCOL['max_loaded_gap_mm'] for r in loaded):
            raise ValueError('Unsupported contact in visual geometry')
    return folder,dict(seed=cfg.seed,scope='one development success; not stability evaluation',
                cohort_size=len(spec['seeds']),successes=sum(r['success'] for r in cohort['records']),
                plan=digest(plan),review=digest(review),steps=steps,weights=weights,
                mesh_sample_count=len(shell['samples']),wrist_min_mm=wrists['min_mm'])


def verify(root,plan,review,index):
    folder,report = preflight(root,plan,review,index)
    movies = {name:movie(folder,name,report['steps']) for name in ('cycle','section')}
    files = {p.name:digest(p) for p in sorted(folder.iterdir()) if p.suffix in ('.npz','.json')}
    return dict(report,movies=movies,files=files)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','plan','review'):
        p.add_argument(k,type=Path)
    p.add_argument('index',type=int)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = verify(args.root,args.plan,args.review,args.index)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Receipt does not match artifacts')
    else:
        save(args.dest,result)
    print(result['seed'],result['steps'],result['successes'],result['cohort_size'])
