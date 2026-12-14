"""Summarize paired training perturbations without selecting a winner by scene.

Only compare a geometric intervention when its reference and variant both
reached the same last command, and explicitly report interruption counts.
Neither window nor labels are evaluated by a deployed policy.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.feedback.pickup_height import PROBES,LENGTH
from experiments.common.stable_review import load


def contrasts(control,trial):
    if control['failure'] or control['samples']!=LENGTH:
        raise ValueError('Missing reference')
    result = dict(failure=trial['failure'],steps=trial['samples'],early_bad_ms=trial['early_violations'],
                  all_bad_ms=trial['violations'],gap_mm=trial['grasp_gap_mm'])
    if trial['failure']:
        return result
    if trial['samples']!=LENGTH:
        raise ValueError('Truncated probe')
    def point(row,stage):
        return np.asarray(row[stage]['tool_in_palm_mm'])
    y = point(trial,'prior')-point(control,'prior')
    shift = point(trial,'grasp')-point(control,'grasp')
    dl = np.asarray(trial['final_mm'])-control['final_mm']
    result.update(precontact_local_mm=y.tolist(),within_grasp_mm=shift.tolist(),
                  final_xyz_change_mm=dl.tolist(),end_xy_change_mm=float(np.linalg.norm(dl[:2])),
                  xy_rms_mm=trial['last_100_rms_mm'],rms_change_mm=trial['last_100_rms_mm']-control['last_100_rms_mm'],
                  tilt_deg=trial['end_tilt_deg'],lift_mm=trial['grasp_end_mm'],left_min_N=trial['left_min_N'],
                  right_peak_N=trial['right_peak_N'],palm_N=trial['palm_peak_N'],
                  force_change_N=trial['right_peak_N']-control['right_peak_N'],
                  airborne_gaps_ms=trial['right_lost'],support_gaps_ms=trial['unsupported_air_ms'],
                  last_support_gaps_ms=trial['support_gaps_500'],material_N=trial['peak_material_N'])
    return result


def aggregate(rows):
    valid = [r for r in rows if not r['failure']]
    result = dict(count=len(rows),completed=len(valid),early_gap_ms=[r['early_bad_ms'] for r in rows],
                  any_gap_ms=[r['all_bad_ms'] for r in rows])
    if valid:
        result.update(median_prior_y_mm=float(np.median([r['precontact_local_mm'][1] for r in valid])),
                      clean_early=sum(r['early_bad_ms']==0 for r in valid),
                      end_rms_improved=sum(r['rms_change_mm']<0 for r in valid),
                      pooled_end_mm=float(np.sqrt(np.mean([r['xy_rms_mm']**2 for r in valid]))),
                      median_end_mm=float(np.median([r['xy_rms_mm'] for r in valid])),
                      max_end_mm=max(r['xy_rms_mm'] for r in valid),
                      median_squeeze_N=float(np.median([r['right_peak_N'] for r in valid])),
                      max_squeeze_N=max(r['right_peak_N'] for r in valid),
                      min_lift_mm=min(r['lift_mm'] for r in valid),
                      lost_ms=sum(r['airborne_gaps_ms'] for r in valid),
                      no_support_ms=sum(r['support_gaps_ms'] for r in valid))
    return result


def compare(source):
    data = load(source)
    if data['autonomous'] or len(set(r['seed'] for r in data['rows']))!=6:
        raise ValueError('Require six matched training records')
    output = {}
    for key in PROBES:
        rows = [dict(seed=r['seed'],**contrasts(r['results']['control'],r['results'][key])) for r in data['rows']]
        summary = aggregate(rows)
        output[key] = dict(rows=rows,summary=summary)
        print(key,summary,flush=True)
    return dict(scope='paired diagnostic: four prior gap cases and two prior controls',
                input_hash=digest(source),probes=output)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    results = compare(args.source)
    if args.check:
        if results!=load(args.dest):
            raise ValueError('Different paired changes')
    else:
        save(args.dest,results)
