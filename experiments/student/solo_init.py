"""Compile an absolute BC initialization. Augmentation and IK stay offline."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from coforobo.control.relative_servo import Gains
from coforobo.expert.solo import DIM, GAIN_NAMES, SCHEMA
from experiments.student.press_motor import apply

ROOT = Path('out/expert/solo04')


def initialize(dest=ROOT):
    sources = [Path('out/student05/field08.npz'),Path('out/student06/memory1.npz')]
    sha = [hashlib.sha256(p.read_bytes()).hexdigest() for p in sources]
    if sha != ['3ac8ad5ba58de74fcc2fc385fb975c187e7330fec6eaf269704a5b341cbe44d8',
               'f1aee0b4342a1406c5dbfa0a84eeab4b75d891bcb0ea1e7f65c2ec83d7df3aec']:
        raise ValueError('BC or calibration digest mismatch')
    with np.load(sources[0]) as data, np.load(sources[1]) as calibration:
        w,cal = dict(data),dict(calibration)
    apply(w,cal.pop('delta'),float(cal.pop('settle')))
    goals = w.pop('goals')
    m,n = goals.shape[:2]
    head = np.zeros((n,m+8,DIM))
    head[:,:m,:-4] = goals.transpose(1,0,2,3).reshape(n,m,-1)
    g = asdict(Gains(k=19,d=.095,i=.1,lock=True,correction=1,rotation=88,angular_d=.34,
                     rebound=.06,squeeze=.012,by=-.035,bx=.01,alpha=.025,orient=.019))
    head[:,0,-4:] = [g[k] for k in GAIN_NAMES]
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/'bc.npz').open('xb') as f:
        np.savez_compressed(f,schema=SCHEMA,head=head,gain_keys=list(g),gains=list(g.values()),
                            **{'enc_'+k:v for k,v in w.items()},**{'cal_'+k:v for k,v in cal.items()})
    (dest/'bc.json').write_text(json.dumps(dict(sources=sha,sha256=hashlib.sha256(
        (dest/'bc.npz').read_bytes()).hexdigest(),head=head.shape),indent=2))


if __name__=='__main__':
    initialize()
