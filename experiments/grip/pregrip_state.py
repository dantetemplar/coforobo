"""Capture before right contact for offline, motor-perturbed grasp training."""
import argparse
from pathlib import Path

import numpy as np

from experiments.common.carry_data import collect
from experiments.common.stable_review import load


def capture(source,wrist,hand,dest):
    info = load(source/'initial.json')
    if info['scope']!='full-development' or info['domain']['pulse'] or info['domain']['seed']>=10**9:
        raise ValueError('Require ordinary development trial')
    with np.load(source/'world.npz') as data:
        if (len(data['qpos'])<=45150+info['domain']['rgb_lag_ms'] or
                np.any(data['right_n'][:40000]) or np.any(data['palm_n'][:40000]) or
                not np.all(data['park_n'][39900:40000]>.1)):
            raise ValueError('No valid pre-grasp checkpoint')
    collect(source,wrist,dest,tick=40000,hand=hand)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source','wrist','hand','dest'):
        p.add_argument(key,type=Path)
    capture(**vars(p.parse_args()))
