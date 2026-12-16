"""Audit one closed episode using applied controls only, no Pi, VLM or IK."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2 import drives

from coforobo.physics import SplitStep
from coforobo.policy.pickup_bc import place
from coforobo.scene.replay_sensors import scene as legacy_scene

from . import portafilter, tamper


def audit(folder):
    initial = json.loads((folder/'initial.json').read_text())
    result = json.loads((folder/'result.json').read_text())
    if 'tamper' in initial and (initial['tamper'] != tamper.VERSION or 'portafilter' not in initial):
        raise ValueError('Unknown tamper scene')
    if 'portafilter' not in initial:
        model = legacy_scene()
    elif initial['portafilter'] == portafilter.VERSION:
        model = portafilter.scene(with_tamper='tamper' in initial, fork=initial.get('fork'))
    else:
        raise ValueError('Unknown portafilter version')
    official = initial.get('drives') == 'unitree_rl_lab/teacher_ff'
    if official:
        drives.apply(model)
    place(model, initial['scene'][:3])
    data = mj.MjData(model)
    recorded = initial.get('physics')
    physics = SplitStep(deterministic=recorded.get('deterministic') if recorded else None)
    if recorded is None and physics.name!='native':
        raise ValueError('Historical replay requires COFOROBO_SIM=native')
    if recorded is not None and recorded!=physics.provenance():
        raise ValueError(f'Exact replay requires {recorded}')
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    data.qpos[:] = initial['qpos']
    tick = 0
    error = 0.
    for path in sorted(folder.glob('step_*')):
        with np.load(path/'world.npz') as world, np.load(path/'telemetry.npz') as telemetry:
            commands = world['applied']
            tau_ff = world['tau_ff'] if 'tau_ff' in world and world['tau_ff'].size else np.zeros((len(commands), model.nu), 'f')
            end = tick + len(commands)
            if tick != world['start_tick'] or end != world['end_tick']:
                raise ValueError(f'Gap in {path}')
            desired = telemetry['desired']
            np.testing.assert_array_equal(desired, np.load(path/'planned.npy')[:len(commands)])
            expected = np.clip(telemetry['command'], *model.actuator_ctrlrange.T)
            if physics.name=='mjlab':
                expected = expected.astype(np.float32)
            np.testing.assert_array_equal(commands, expected)
            before = np.empty((len(commands), model.nq))
            for i, ctrl in enumerate(commands):
                before[i] = data.qpos
                physics.begin(model, data)
                data.ctrl[:] = ctrl
                data.qfrc_applied[:] = 0.
                if official and tau_ff.shape[0] == len(commands):
                    data.qfrc_applied[dofs] = tau_ff[i]
                physics.finish(model, data)
            # A forbidden contact aborts after integration but before the last judge sample.
            n = len(commands) - int(result['failure'] == 'Unexpected contact' and end == result['ticks'])
            if n:
                np.testing.assert_allclose(before[:n], world['qpos'], atol=1e-8, rtol=0)
            np.testing.assert_allclose(data.qpos, world['end_qpos'], atol=1e-8, rtol=0)
            np.testing.assert_allclose(data.qvel, world['end_qvel'], atol=1e-7, rtol=0)
            error = max(error, float(abs(data.qpos-world['end_qpos']).max()))
            tick = end
    if tick != result['ticks'] or data.warning.number.any():
        raise ValueError('Incomplete or unstable replay')
    return dict(steps=tick, max_boundary_qpos_error=error)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    print(json.dumps(audit(parser.parse_args().episode)))
