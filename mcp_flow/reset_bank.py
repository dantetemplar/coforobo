"""Index training-only reset candidates. Replay from zero; no state injection or BC labels."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.audit.bare_score import evaluate, supported
from coforobo.control.proprio import Packet
from coforobo.util import digest, load

from .bare import BareRun
from .collect_bare import check_arrays, check_session


def candidates(run, world, info):
    q = world['qpos']
    air = q[:, -5] - q[0, -5]
    support = supported(world['base_n'], world['handle_mat_n'], world['grip_n'])
    grasp = world['right_n'].sum(1) + world['palm_n']
    parked = world['park_n']
    force = world['tool_forces'][:, 2, 2]
    base = world['base_n']
    anchor = run.cell.return_tick
    if not anchor:
        return
    for action in info['actions']:
        t = action['end_tick']
        if t < anchor + 100 or t >= len(q) or not support[t-100:t].all():
            continue
        if np.any(force[:t] > .5):
            break
        basket = Rotation.from_quat(q[t, [-10, -9, -8, -11]])
        tool = Rotation.from_quat(q[t, [-3, -2, -1, -4]])
        relative = basket.inv().apply(q[t, -7:-4] - q[t, -14:-11]) * 1000
        tilt = np.degrees(np.arccos(np.clip((basket.inv()*tool).as_matrix()[2, 2], -1, 1)))
        tcp, _ = run._fk('right', q[t, :52])
        data = mj.MjData(run.model)
        data.qpos[:] = q[t]
        mj.mj_fwdPosition(run.model, data)
        distance = np.linalg.norm(tcp - data.geom('tamper_knob').xpos)*1000
        if parked[t-1] > .5 and grasp[t-1] < .1:
            family = 'near_object' if distance < 75 else 'reaching'
        elif (air[t-100:t].min() > .003 and parked[t-100:t].max() < .1 and grasp[t-100:t].min() > .5):
            family = 'near_goal' if np.linalg.norm(relative[:2]) < 10 else 'stable_grasp'
        else:
            continue
        yield dict(tick=t, family=family, xy_mm=relative[:2].tolist(), tilt_deg=float(tilt),
                   tcp_knob_mm=float(distance), bottom_N=float(base[t-1]))


def replay(folder):
    result = load(folder / 'episode/result.json')
    info, audit = result['info'], result['diagnosis']
    splits = load(Path('experiments/student/split01.json'))
    if info['seed'] in {item['seed'] for part in ('val', 'test') for item in splits[part].values()}:
        raise ValueError('Held-out scene')
    if (info != load(folder / 'episode/initial.json') or folder.name != f"seed_{info['seed']}"
            or info['scope'] != 'mcp-bare-free' or info['discarded'] or info['failure']
            or info['mujoco'] != mj.__version__ or info['drives'] != 'unitree_rl_lab/teacher_ff'):
        raise ValueError('Incompatible recording')
    check_session(folder, info, audit)
    receipt = check_arrays(folder, info, audit)
    run = BareRun(folder, info['seed'])
    try:
        if run.cfg.coffee != info['domain']['coffee']:
            raise ValueError('Coffee version changed')
        with np.load(folder / 'episode/world.npz') as world:
            goal = run.initial.copy()
            for i, command in enumerate(world['nominal']):
                goal[run.cell.pos] = command
                failure = run.cell.step(goal)
                if failure or run.cell.coffee_fault:
                    raise ValueError((i, failure, run.cell.coffee_fault))
            for key, values in run.cell.trace.items():
                np.testing.assert_array_equal(values, world[key], err_msg=key)
            np.testing.assert_array_equal(run.cell.fields, world['fields'])
            np.testing.assert_array_equal(run.cell.data.qpos, world['end_qpos'])
            np.testing.assert_array_equal(run.cell.data.qvel, world['end_qvel'])
            for key, values in run.cell.powder.particle_log().items():
                np.testing.assert_array_equal(values, world[key], err_msg=key)
            np.testing.assert_array_equal(run.cell.powder.surface(), world['final_surface'])
            if evaluate(run.cell, None) != audit:
                raise ValueError('Audit changed on replay')
            with np.load(folder / 'episode/packets.npz') as packets:
                history = run.cell.controller.history
                for key in Packet.__annotations__:
                    np.testing.assert_array_equal([getattr(h[0], key) for h in history], packets[key], err_msg=key)
                for j, key in enumerate(('base', 'wrench', 'estimate_N', 'extra_mm', 'relief_mm', 'desired',
                                         'speed', 'command'), 1):
                    np.testing.assert_array_equal([h[j] for h in history], packets[key], err_msg=key)
            rows = list(candidates(run, world, info))
        return dict(seed=info['seed'], coffee=run.cfg.coffee, mujoco=mj.__version__, drives=info['drives'],
                    source=digest(folder / 'episode/initial.json'), hashes=receipt['hashes'],
                    source_physical=audit['physical'], replay_steps=i+1, candidates=rows,
                    status='replay_matched_not_certified', split='train')
    finally:
        run.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path, help='New candidate index (defaults to the episode directory)')
    args = parser.parse_args()
    result = replay(args.folder)
    with (args.output or args.folder / 'reset_candidates.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print('Replay steps:', result['replay_steps'], 'candidates:', len(result['candidates']))
