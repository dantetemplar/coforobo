"""Full-cycle on-policy rewards shared between native MuJoCo and WBC-Mjlab."""
import numpy as np
import torch

from experiments.common.barista import WEIGHT, windows
from experiments.common.feedback_trial import trial
from experiments.ppo.ppo import Agent, Residual
from experiments.common.estimator import StandingH2


def rewards(log, vectors, count, success):
    """Physical milestones pay once, not for lingering. No privileged actor input."""
    if count < 1:
        raise ValueError('Missing policy decisions')
    out = np.zeros(count)
    out[-1] = 5. if success else -5.
    if vectors is not None and not len(vectors):
        return out
    n = len(log['dose'])
    stride = 5 if vectors is None else 100
    if not 0 < n <= stride*count:
        raise ValueError('Missing or extra physics steps')
    grip = log['grip_n'].min(1) > .5
    xyz, dose = log['basket_xyz'], log['dose']
    lifted = grip & (xyz[:, 2] > 1.175) & (log['fork_n'] < .25)
    if vectors is not None:
        lifted &= log['mat_n'] < .1
    seated = grip & (log['fork_n'] > .25) & np.maximum.accumulate(lifted)
    if 'station_xy' in log:
        chute = np.tile([.416, .265, 1.19], (n, 1))
        chute[:, :2] += log['station_xy']
        seated &= np.linalg.norm(xyz-chute, axis=1) < .006
    elif 'grinder_xy' in log:
        chute = np.array([.416, .265, 1.19])
        chute[:2] += log['grinder_xy']
        seated &= np.linalg.norm(xyz-chute, axis=1) < .006
    press = seated & (log['travel'] >= .004) & (log['pad_n'] > .2)
    over_mat = (abs(xyz[:, 0]-.39) < .127) & (abs(xyz[:, 1]) < .084)
    returned = lifted & over_mat & (dose >= 1.) & (log['travel'] < .0005)
    for mask, weight in ((grip, .5), (lifted, 1.), (seated, 1.), (press, .5), (returned, 2.)):
        if mask.any():
            out[mask.argmax()//stride] += weight
    np.add.at(out, np.arange(n)//stride, 2.*np.diff(np.maximum.accumulate(dose), prepend=0.))

    # Smooth effort cost in units of the tool's weight, not a strength rating.
    # Account for duration and for increases of the running peak separately.
    forces = windows(log, vectors)
    fork = forces[:, 0]/WEIGHT
    cost = .00015*fork**2 + .001*np.maximum(forces[:, 1]-2., 0.)**2
    np.add.at(out, np.arange(len(cost))//5, -cost)
    peak = fork if vectors is None else np.linalg.norm(np.asarray(vectors)[:, 0], axis=1)/WEIGHT
    shock = 20.*np.tanh(.0001*np.maximum.accumulate(peak)**3)
    np.add.at(out, np.arange(len(peak))//stride, -np.diff(shock, prepend=0.))
    return out


def collect(task):
    state, seed, index, suite, noise_seed, mode = task
    torch.set_num_threads(1)
    torch.manual_seed(noise_seed)
    agent = Agent()
    agent.load_state_dict(state)
    agent.eval()
    layer = Residual(agent, StandingH2().order, deterministic=mode != 'train')
    row, log, vectors = trial((None, index, suite, True, mode), learner=layer, seed=seed, capture=False)
    log['grinder_xy'] = row['scene'][3:]
    reward = rewards(log, vectors, len(layer.records), row['task_success'])
    row.update(mode=mode, decisions=len(reward), reward=float(reward.sum()), noise_seed=noise_seed)
    return row, layer.batch(reward) if mode == 'train' else None
