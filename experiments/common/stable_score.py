"""Out-of-band full Held Press judgment. No actor inputs or clocked event schedule."""
from dataclasses import asdict

import numpy as np

from experiments.tamping.check_tamp_fix import assess
from experiments.common.held_press import VERSION as HELD
from experiments.stable.late_score import score


def surfaces(bed):
    return dict(final_surface=bed.surface(),density=bed.density,loose=bed.h,
                initial_height=bed.initial)


def cycle(w, cfg, failure, anchor, bulk):
    # Use the first 90 mm lift as the physical boundary for scoring the
    # pre-tamp distribution. Unloading/parking cannot count as an initial lift.
    q = w['qpos']
    airborne = np.flatnonzero(q[:,62]-q[0,62]>.090)
    end = int(airborne[0])+101 if len(airborne) else len(q)
    end = min(len(q),end)
    prefix = {k:v[:end] for k,v in w.items() if isinstance(v,np.ndarray) and v.ndim and len(v)==len(q)}
    prefix.update(fields=w['fields'][:(end+99)//100],spill=w['spill'])
    early = score(prefix,cfg,failure if end==len(q) else None,anchor)
    info = dict(domain=asdict(cfg),holder_mode=HELD,return_tick=anchor,bulk=bulk,
                failure=failure or (None if anchor else 'No loaded return'))
    result = assess(w,info)
    if result['success'] and not early['through_lift']:
        result.update(success=False,failure='; '.join(early['errors']))
    return result, early
