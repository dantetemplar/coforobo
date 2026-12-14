"""Physical results, trajectory diversity and measured response; judge only, not BC input."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mcp_flow.spatial import verify
from mcp_flow.spatial_teacher import tcp, TCP
from experiments.common.cell_teacher import save
from experiments.common.press_cell import Station

BLOCKS = {'align': ('left', 1600), 'approach_tamper': ('right', 2400), 'carry': ('right', 1500)}


def routes(folder, meta):
    m, _ = Station.from_record(meta['domain']).build()
    d = mj.MjData(m)
    with np.load(folder/'world.npz') as data:
        q = data['qpos']
    result = {}
    for key, (side, duration) in BLOCKS.items():
        start = meta['stages'][key]
        points, angles = [], []
        for t in np.linspace(start, start+duration, 101).round().astype(int):
            d.qpos[:] = q[t]
            mj.mj_kinematics(m, d)
            pos, rot = tcp(d, side, TCP[side])
            points.append(pos*1000.)
            angles.append(rot)
        result[key] = (np.array(points), np.array(angles))
    return result


def distance(a, b):
    xyz = np.linalg.norm(a[0]-b[0], axis=1)
    relative = a[1] @ b[1].transpose(0, 2, 1)
    angles = np.degrees(Rotation.from_matrix(relative).magnitude())
    return xyz, angles


def variation(paths):
    if len(paths) < 2:
        raise ValueError('Need at least two trajectories')
    diffs = np.asarray([distance(a, b) for i, a in enumerate(paths) for b in paths[:i]])
    return np.sqrt(np.mean(diffs**2, axis=(0, 2))).tolist()


def corrections(folder):
    events = [json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    obs = {e['state']: e['response'] for e in events if 'response' in e and 'wrists' in e['response']}
    replies = {e['call_id']: e for e in events if 'response' in e}
    changes = []
    for e in events:
        if e.get('tool') != 'trim' or e['call_id'] not in replies:
            continue
        after = replies[e['call_id']]
        if after['response'].get('error'):
            continue
        def norm(o):
            if 'hover_fix' in o:
                delta = o['hover_fix']
                return [float(np.linalg.norm(delta[:3])), float(np.linalg.norm(delta[3:]))]
            return [float(np.linalg.norm(o['basket_minus_foot_mm'][:2])), float(np.linalg.norm(o['tilt_fix_deg']))]
        changes.append(dict(stage=obs[e['state']]['next'], before=norm(obs[e['state']]),
                            after=norm(after['response']), command=e['request']['pose']))
    return changes


def inspect(folder, *, live):
    meta = json.loads((folder/'initial.json').read_text())
    result = json.loads((folder/'result.json').read_text())
    row = dict(seed=meta['domain']['seed'], success=result['success'], failure=result['failure'], samples=result['samples'])
    if live and result['success']:
        row.update(verify(folder, meta))
        row['corrections'] = corrections(folder.parent)
    if result['success']:
        row.update(hold_gaps_ms=result['hold']['gaps_ms'], peak_N=result['peak_N'],
                   motion_mm=result['hold']['motion_during_press_mm'], spill=result['spill'],
                   relief_mm=result['relief_mm'], tilt_deg=result['max_tilt_deg'])
    return meta, row


def compare(root):
    plan = json.loads((root/'plan.json').read_text())
    records, pairs = [], []
    for seed, tag in zip(plan['paired'], plan['live'], strict=True):
        baseline, spatial = root.parent/'hold_01'/f's{seed}', root/tag/'episode'
        a, old = inspect(baseline, live=False)
        b, new = inspect(spatial, live=True)
        if a['domain'] != b['domain'] or old['seed'] != seed:
            raise ValueError('Not a matched reset')
        entry = dict(base=old, live=new)
        records.append(entry)
        if not (old['success'] and new['success']):
            continue
        control, experiment = routes(baseline, a), routes(spatial, b)
        pairs.append((control, experiment))
        entry['maximum_change'] = {k: [float(v.max()) for v in distance(control[k], experiment[k])] for k in BLOCKS}
    diversity = {k: {name: variation([pair[i][k] for pair in pairs]) for i, name in enumerate(('base', 'live'))}
                 for k in BLOCKS} if len(pairs) > 1 else {}
    return dict(records=records, units='translation mm, rotation deg; trim: XY before press, XYZ otherwise',
                pairwise_rms=diversity)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    comparison = compare(args.root)
    save(args.output, comparison)
    print(comparison['pairwise_rms'])
