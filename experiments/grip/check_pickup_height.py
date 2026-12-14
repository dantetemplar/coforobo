"""Audit recorded training probes against identical precontact states and drives."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.feedback.pickup_height import START,LENGTH,GRASP,KEYS,PROBES,placement,drive,measure
from experiments.common.press_cell import Station
from experiments.common.stable_review import load

SOURCES = ('council0_1','tracking0_0','tracking0_3','trustpair0_2','seat1_0','seat1_2')


def verify(folder,expected,survey):
    info = load(folder/'source.json')
    records = load(folder/'results.json')
    src = Path(info['source'])
    meta = load(src/'initial.json')
    cfg = Station.from_record(meta['domain'])
    if (src.name!=expected or info['autonomous'] or info['probes']!=PROBES or list(records)!=list(PROBES)
            or cfg.seed>=10**9 or cfg.seed!=info['seed'] or cfg.pulse or 'intervention' in meta
            or info['wrist']!=meta['wrist'] or info['hand']!=meta['hand'] or info['lag']!=cfg.rgb_lag_ms
            or digest(src/'world.npz')!=info['world'] or info['world']!=survey['world']):
        raise ValueError('Different selection or model')
    with np.load(src/'world.npz') as data:
        control = {k:data[k][START:START+LENGTH] for k in (*KEYS,'nominal','desired')}
    model,_ = cfg.build()
    delta,direction = placement(model,control['nominal'],cfg.rgb_lag_ms)
    np.testing.assert_array_equal(info['direction'],direction)
    np.testing.assert_array_equal(info['mrad_per_mm'],delta)
    files = {}
    for key,mm in PROBES.items():
        result = records[key]
        p = folder/(key+'.npz')
        files[key] = digest(p)
        with np.load(p) as data:
            trace = dict(data)
        n = len(trace['qpos'])
        prefix = LENGTH if not mm else 101+cfg.rgb_lag_ms
        if (n<prefix or n>LENGTH or (not result['failure'] and n!=LENGTH)
                or (not mm and result['failure']) or len(trace['normal'])!=n):
            raise ValueError('Truncated branch')
        for k,t in control.items():
            np.testing.assert_array_equal(trace[k][:prefix],t[:prefix])
        request = drive(control['nominal'],cfg.rgb_lag_ms,delta,mm)
        np.testing.assert_array_equal(trace['nominal'],request[:n])
        if abs(np.diff(trace['desired'],axis=0)).max()>.004:
            raise ValueError('Recorded slew violation')
        ids = trace['ids']
        gaps = trace['gaps']
        actual = measure(model,trace,info['lag'],result['failure'])
        np.testing.assert_array_equal(trace['ids'],ids)
        np.testing.assert_array_equal(trace['gaps'],gaps)
        if actual!=result:
            raise ValueError('Different probe metrics')
        if not mm:
            # Exact per-link loads can reveal more than thresholded skin.
            if actual['early_violations']<survey['violations'] or actual['grasp_gap_mm']+1e-7<survey['max_gap_mm']:
                raise ValueError('Lost a previously observed violation')
        if n>=GRASP and not np.isfinite(trace['right_n']).all():
            raise ValueError('Invalid load data')
    if records['control']!=records['repeat']:
        raise ValueError('Disagreement between identical drives')
    print(expected,[(k,v['early_violations'],v['violations'],round(v['grasp_gap_mm'],4),
                     round(v.get('last_100_rms_mm',-1.),3),v['failure']) for k,v in records.items()],flush=True)
    return dict(seed=cfg.seed,source=expected,hashes=files,results=records)


def summarize(rows):
    if len(set(r['seed'] for r in rows))!=len(SOURCES):
        raise ValueError('Duplicate training scene')
    stats = {}
    for k in PROBES:
        trials = [r['results'][k] for r in rows]
        complete = [r for r in trials if not r['failure']]
        stats[k] = dict(failed=sum(bool(r['failure']) for r in trials),
                        early_bad=[r['early_violations'] for r in trials],
                        total_bad=[r['violations'] for r in trials],
                        gaps=[r['right_lost'] for r in trials],
                        min_lift_mm=min((r['lift_mm'] for r in complete),default=None),
                        max_peak_N=max((r['right_peak_N'] for r in complete),default=None),
                        last_100_rms_mm=[r.get('last_100_rms_mm') for r in trials])
    return stats


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    survey = {r['name']:r for r in load(args.root/'pickupgaps1.json')['records']}
    rows = [verify(args.root/f'palmy{i}',name,survey[name]) for i,name in enumerate(SOURCES)]
    report = dict(autonomous=False,scope='selected pre-grasp probes, four affected and two controls',
                  rows=rows,summary=summarize(rows))
    if args.check:
        if report!=load(args.dest):
            raise ValueError('Different probe comparison')
    else:
        save(args.dest,report)
