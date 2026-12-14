"""Additional offline angular supervision from perturbed physical pickup branches."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from coforobo.perception.dino_encoder import digest
from experiments.common.compress_net import NOMINAL
from experiments.common.stable_review import load


def augmented(path,stroke,encoder,queries,*,bounded=False):
    from experiments.grip.train_compress import sensors
    info = load(path/'report.json')
    control = load(path.parent/'zero/report.json')
    if (info['scope']!='offline grasp perturbation' or info['autonomous'] or info['failure']
            or info['seed']>=10**9 or not np.any(info['xy_mm']) or info['matched_teacher']
            or not control['matched_teacher'] or control['world']!=info['world']
            or info['unsupported_ms'] or info['max_offset_mm']>=.5 or not 50.<info['peak_N']<115.):
        raise ValueError('Require a supported perturbed training example and exact control')
    reference = Path(info['reference'])
    meta = load(reference/'source.json')
    if (reference not in queries or meta['seed']!=info['seed'] or meta['world']!=info['world']
            or digest(Path(info['source'])/'world.npz')!=info['world']):
        raise ValueError('Inconsistent training split or source')
    stages = info['stages']
    a,b,c = (stages[k] for k in ('press','unload','rejoin'))
    if a!=info['prior'] or not a<b<c or c+600!=info['steps']:
        raise ValueError('Unexpected label interval')
    grid = np.r_[np.linspace(a,b-1,3050),np.linspace(b,c-1,3850),np.arange(c,c+600)].round().astype(int)
    with np.load(path/'trajectory.npz') as data:
        if data['grip_n'].min()<=.5 or len(data['nominal_prefix'])!=a:
            raise ValueError('Broken grip or nominal prefix')
        # The arm perturbation has ended well before pressure supervision.
        with np.load(reference/'labels.npz') as source:
            np.testing.assert_array_equal(data['nominal_prefix'][-3000:],source['actor_input'])
        anchor = data['nominal_prefix'][-1,NOMINAL]
        base = np.tile(anchor,(len(grid),1))
        base[:,8:] += stroke
        telemetry = sensors(data,encoder=encoder)[grid]
        delta = (data['desired'][grid,31:]-base[:,8:])*1000
    y = gaussian_filter1d(delta,15.,axis=0)
    y += 55.*np.gradient(y,axis=0)
    # No pairing with the unperturbed learner's packets: its grasp differed.
    x = np.column_stack((base,telemetry))[::5]
    if bounded:
        from experiments.grip.bounded_targets import constrain
        target,stats = constrain(base[::5],y[::5])
        print('bounded',path,stats,flush=True)
        return x,target
    return x,y[::5].clip(-40.,40.)
