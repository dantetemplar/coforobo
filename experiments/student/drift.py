"""One training roll-in: compare actual drift and input substitution, no retraining."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from coforobo.policy.visual_student import JOINTS
from experiments.student.fit import history_indices, load_student


@torch.no_grad()
def probe(root: Path, clean: Path, live: Path):
    torch.set_num_threads(1)
    offline, student = [torch.load(p,weights_only=True,map_location='cpu') for p in (clean,live)]
    n = len(student['ticks'])
    times = student['ticks']
    if n > len(offline['sensors']) or any(t != times[0]+100*j for j,t in enumerate(times)):
        raise ValueError('Not a matching 10 Hz prefix')
    idx = history_indices(torch.zeros(n,dtype=torch.long))
    difference = (offline['sensors'][:n,-45:]-student['sensors'][:,-45:]).abs()
    result = dict(episode=offline['report']['name'], decisions=n,
                  previous_left_max_mrad={t:float(difference[i,17:24].max()*1000) for i,t in enumerate(times)})
    ref = offline['delta'][:n,4,JOINTS]
    for key in ('bc','dagger'):
        model = load_student(root/(key+'.pt'),'cpu')
        scores = {}
        for camera, v in [('teacher',offline),('student',student)]:
            for body, s in [('teacher',offline),('student',student)]:
                delta = model(v['vision'][idx],s['sensors'][idx])[:,4]
                # This is disagreement with the nominal delta, not the correct
                # recovery action for an off-trajectory observation.
                scores[f'{camera}_vision_{body}_body'] = float((delta-ref).abs().mean()*1000)
        result[key] = scores
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clean',type=Path)
    parser.add_argument('live',type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(Path('out/student01'),args.clean,args.live),indent=2,allow_nan=False))
