"""Supplement offline DAgger training with loaded-state withdrawal queries only."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from coforobo.perception.dino_encoder import digest
from experiments.common.compress_net import NOMINAL
from experiments.common.stable_review import load


def align(prior,count,delay=0):
    if not 0<=delay<=2000 or not 3050<prior-delay<=3300 or not 1000<=count<=5200:
        raise ValueError('Unexpected label coverage')
    return np.linspace(prior,prior+count-1,3850-delay).round().astype(int)


def labelled(path,stroke,encoder):
    from experiments.grip.train_compress import sensors
    info = load(path/'report.json')
    base_info = load(path.parent/'source.json')
    folder = Path(info['source'])
    delay = info.get('delay',0)
    if (info['scope']!='privileged withdrawal only' or info['autonomous'] or info['seed']>=10**9
            or info['failure'] or info['end_mm'][2]<=8. or info['max_offset_mm']>=.5 or info['unsupported_ms']
            or base_info['seed']!=info['seed'] or info['world']!=digest(folder/'world.npz')
            or info['loaded_ms']!=base_info['teacher_from_ms']+3050+delay):
        raise ValueError('Not a matched supported withdrawal')
    start,n = info['prior'],info['steps']
    at = align(start,n,delay)
    with np.load(path/'labels.npz') as data:
        if len(data['qpos'])!=start+n or len(data['nominal_prefix'])!=start or data['grip_n'].min()<=.5:
            raise ValueError('Incomplete loaded prefix or lost grasp')
        teacher = data['desired'][at,31:]
        context = sensors(data,encoder=encoder)[at]
        anchor = data['nominal_prefix'][start-3050-delay-1,NOMINAL]
        base = np.tile(anchor,(len(at),1))
        base[:,8:] += stroke[3050+delay:6900]
        with np.load(folder/'world.npz') as log:
            segment = slice(info['loaded_ms']-start,info['loaded_ms'])
            for k in ('qpos','desired','ctrl','tool_forces','depth'):
                np.testing.assert_array_equal(data[k][:start],log[k][segment])
            np.testing.assert_array_equal(data['nominal_prefix'],log['nominal'][segment])
    # The first derivatives and normalization below are exclusively action
    # supervision. Context ends at the previous causal packet on every row.
    raw = 1000.*(teacher-base[:,8:])
    y = gaussian_filter1d(raw,15.,axis=0)
    y += 55.*np.gradient(y,axis=0)
    x = np.column_stack([base,context])
    return x[::5],y[::5].clip(-40.,40.)
