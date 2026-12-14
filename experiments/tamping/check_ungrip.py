"""Compare local motor probes, never an episode score or deployment recipe."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.press_cell import Station
from experiments.common.proximal_gap import distances,runs
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load
from experiments.tamping.ungrip_search import START,END,LONG_END,KEYS,PROBES,WIDE,perturb


def verify(dest,wide=False):
    end,probes = (LONG_END,WIDE) if wide else (END,PROBES)
    info = load(dest/'source.json')
    rows = load(dest/'results.json')
    src = Path(info['folder'])
    stem = src/'world.npz'
    meta = load(src/'initial.json')
    d = Station.from_record(meta['domain'])
    if (info['autonomous'] or d.seed>=10**9 or info['world']!=digest(stem) or info['start']!=START
            or info['end']!=end or info['exact']!=list(KEYS) or list(rows)!=list(probes)
            or info['probes']!={k:{str(i):v for i,v in p.items()} for k,p in probes.items()}):
        raise ValueError('Different source or experiment')
    with np.load(stem) as source:
        record = {k:source[k][START:end] for k in (*KEYS,'desired')}
    model,_ = d.build()
    digest_by_name = {}
    for key,parameters in probes.items():
        f = dest/(key+'.npz')
        digest_by_name[key] = digest(f)
        row = rows[key]
        if row['failure']:
            if not parameters:
                raise ValueError('Control must not fail')
            continue
        with np.load(f) as data:
            expected = record['desired']+perturb(parameters,end)
            if row['samples']!=end-START or np.max(abs(np.diff(expected,axis=0)))>.004:
                raise ValueError('Invalid probe sequence')
            np.testing.assert_array_equal(expected,data['desired'])
            for k in KEYS:
                stop = 100 if parameters else end-START
                np.testing.assert_array_equal(record[k][:stop],data[k][:stop])
            norm = data['normal']
            if (not np.isfinite(norm).all() or norm.min()<0. or (norm>data['right_n'][:,1]+1.e-7).any()):
                raise ValueError('Invalid contact load')
            ids = np.flatnonzero(norm>.5)
            np.testing.assert_array_equal(ids,data['idx'])
            gap = distances(model,data['qpos'],ids)
            np.testing.assert_array_equal(gap,data['gaps'])
            bad = ids[gap>PROTOCOL['max_loaded_gap_mm']]
            movement = np.linalg.norm(data['qpos'][-1,60:63]-record['qpos'][-1,60:63])*1000
            if (len(bad)!=row['violations'] or len(ids)!=row['loaded'] or runs(bad+START)!=row['intervals']
                    or gap.max(initial=0.)!=row['gap_mm'] or norm.max()!=row['peak_N']
                    or row['shift_from_control_mm']!=movement or row['min_grip_N']!=data['grip_n'].min()
                    or row['min_park_last100_N']!=data['park_n'][-100:].min()
                    or row['remaining_right_N']!=(data['right_n'].sum(1)+data['palm_n'])[-100:].max()):
                raise ValueError('Different recorded outcome')
    if rows['control']!=rows['repeat']:
        raise ValueError('Control drift')
    return dict(seed=d.seed,record=info['world'],folder=dest.name,traces=digest_by_name,rows=rows)


def compare(records):
    if not records or len(set(r['seed'] for r in records))!=len(records):
        raise ValueError('Need distinct scenes')
    out = {}
    for k in records[0]['rows']:
        rows = [r['rows'][k] for r in records]
        ok = [r for r in rows if not r['failure']]
        out[k] = dict(failed=len(rows)-len(ok),violations=[r.get('violations') for r in rows],
                      gaps=[r.get('gap_mm') for r in rows],max_shift_mm=max((r['shift_from_control_mm'] for r in ok),default=None),
                      min_park_N=min((r['min_park_last100_N'] for r in ok),default=None),
                      max_remnant_N=max((r['remaining_right_N'] for r in ok),default=None))
        print(k,out[k]['violations'],[None if v is None else round(v,4) for v in out[k]['gaps']],out[k]['max_shift_mm'])
    return dict(autonomous=False,scope='middle proximal gap only during local release, not total validity',
                records=records,summary=out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--check',action='store_true')
    p.add_argument('--wide',action='store_true')
    args = p.parse_args()
    report = compare([verify(f,args.wide) for f in args.folders])
    if args.check:
        if load(args.dest)!=report:
            raise ValueError('Different ungrip report')
    else:
        save(args.dest,report)
