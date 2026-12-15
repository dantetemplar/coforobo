"""Score physical events, not successful API calls or an expected action schedule."""


from __future__ import annotations

import numpy as np

from coforobo.audit.audit_tamp import grasp_stats
from coforobo.audit.tamp_score import assess as score_press
from coforobo.env.bed import FLOOR, MASK, Bed
from coforobo.env.powder import LIP, Batch
from coforobo.types import JsonObject, Trace


def assess(log: Trace, info: JsonObject, failure: str | None=None) -> JsonObject:
    n = len(log.get('ctrl', ()))
    if failure or log['interrupted'] or not info.get('return_tick'):
        return dict(samples=n, failure=failure or 'Missing return', task_success=False, eligible=False)
    bed = Bed(Batch(**info['batch']), peaks=info['domain'].get('peaks', False))
    bed.initial = log['initial_height']
    bed.stroke = np.maximum(.0001, bed.initial-.0106)
    bed.h = log['loose']
    bed.fill = 1.
    if bed.h.shape != (MASK.sum(),) or bed.h.min() < 0 or abs(bed.h.sum()/bed.capacity+log['spill']-1) > 1e-10:
        raise ValueError('Invalid final material balance')
    result = score_press(log, batch=bed.batch, material=bed, prefix_end=info['return_tick'])
    grasps = grasp_stats(log)
    q = log['qpos']
    errors = []
    if not result['task_success']:
        errors.append(result['failure'])
    if log['spill'] > .02 or log['spill'] < 0:
        errors.append('Spill')
    if np.max(bed.surface()) >= LIP or np.min(bed.surface()) <= FLOOR:
        errors.append('Invalid final surface')
    if any(g['fewer_than_two_ms'] or not g['air_ms'] for g in grasps.values()):
        errors.append('Insufficient airborne contacts')
    if not (np.all(log['heel_n'][-500:] > .1) and np.ptp(q[-500:, 60:63], axis=0).max() < .0005):
        errors.append('Unstable finish')
    # Separate conservative IL admission screen. Not manufacturer force limits.
    review = []
    if grasps['tamper']['peak_sum_N'] > 90 or grasps['holder']['peak_sum_N'] > 60:
        review.append('Review squeeze')
    if result['grinding']['contact']['review']:
        review.append('Review fork')
    if info['distribution']['after_mm'] >= info['distribution']['before_mm']:
        review.append('No measured leveling')
    if np.ptp(bed.surface()) > .0008:
        review.append('Uneven final surface')
    return dict(result, grasp=grasps, spill_fraction=float(log['spill']), final_grid_ptp_mm=float(np.ptp(bed.surface())*1000),
                task_success=not errors, failure='; '.join(errors) or None, review=review,
                eligible=not errors and not review)
