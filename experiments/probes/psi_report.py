"""Verify paired Psi0 motor-probe receipts and show the scene-wise comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.probes.psi_transfer import HEADER, MANIFEST, ROOT, SPLIT, sample


def compare(pre,control,rows,seed):
    if pre['variant']!='pretrained' or control['variant']!='scrambled':
        raise ValueError('Missing paired control')
    for r in (pre,control):
        if (r['header'],r['split'],r['manifest'],r['rows'],r['seed'])!=(HEADER,SPLIT,MANIFEST,rows,seed):
            raise ValueError('Input mismatch')
    if any(pre['scores'][k]!=control['scores'][k] for k in ('mean','hold','linear')):
        raise ValueError('Unpaired baselines')
    scores = dict(pre['scores'],scrambled=control['scores']['scrambled'])
    for row in scores.values():
        if (len(row['by_scene'])!=9 or not np.isfinite(list(row['by_scene'])).all()
                or not np.isclose(np.mean(row['by_scene']),row['mae_mrad'])):
            raise ValueError('Incomplete scenes or inconsistent aggregation')
    pairs = {}
    for key in ('scrambled','linear','hold'):
        diff = np.subtract(scores['pretrained']['by_scene'],scores[key]['by_scene'])
        pairs[key] = dict(wins=int((diff<0).sum()),ties=int((diff==0).sum()),
                          mean_delta_mrad=float(diff.mean()),median_delta_mrad=float(np.median(diff)))
    return dict(pairs=pairs,scores={key:{k:v for k,v in row.items() if k!='by_scene'}
                                    for key,row in scores.items()})


def report(root: Path,seed: int):
    _,_,_,rows = sample(seed)
    results = [json.loads((root/f'{name}_{seed}.json').read_text()) for name in ('pretrained','scrambled')]
    summary = compare(*results,rows,seed)
    smoke = json.loads((root/'smoke.json').read_text())
    if (smoke['header']!=HEADER or not smoke['training_only'] or not smoke['reload_exact']
            or smoke['rows']!=sample(173)[-1][:2] or len(smoke['steps'])!=3
            or not smoke['loss_after']<smoke['steps'][0]['loss']):
        raise ValueError('Incomplete training smoke')
    return dict(seed=seed,training_windows=43,validation_windows=18,**summary,
                training_smoke=dict(before=smoke['steps'][0]['loss'],after=smoke['loss_after'],
                                    parameters=smoke['trainable']),physical_evaluation='not assessed')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=173)
    print(json.dumps(report(ROOT,parser.parse_args().seed),indent=2,allow_nan=False))
