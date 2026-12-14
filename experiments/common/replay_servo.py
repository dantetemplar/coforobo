"""Verify WBC 1 kHz commands in the same MuJoCo compiler as the original run."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.night.audit_warp import load as read_log, require
from experiments.common.controller import Controller
from experiments.common.proprio import Packet


def replay_warp(folder):
    """Rebuild the 1 kHz servo from the 50 Hz policy output and packet log only.

    This is not a replay of Warp dynamics or the vision system.
    """
    require(mj.__version__ == '3.11.0', 'Use wbc/.venv: compiled servo damping depends on MuJoCo version')
    t, w = [read_log(folder/(name+'.npz')) for name in ('telemetry', 'world')]
    controller = Controller()
    order = controller.state.order
    np.testing.assert_array_equal(t['q'][::20][:, order], w['qpos_before'][:, 7:52])
    previous = t['q'][0, order]
    worst, relief_error = 0., 0.
    for block, target in enumerate(w['actions'].astype(float)):
        speed = (target-previous)/.02
        for i, desired in enumerate(np.linspace(previous, target, 21)[1:], 20*block):
            packet = Packet(**{k: t[k][i] for k in Packet.__annotations__})
            command = controller.command(packet, desired, speed)
            worst = max(worst, float(np.max(abs(command-t['command'][i]))))
            relief_error = max(relief_error, abs(controller.servo.relief*1000-t['relief_mm'][i]))
        previous = target
    np.testing.assert_allclose(t['relief_mm'][19::20], w['relief_mm'], atol=1e-8, rtol=0.)
    require(worst < 1e-7 and relief_error < 1e-7, 'Warp sensor-to-command mismatch')
    return dict(mujoco=mj.__version__, steps=len(t['q']), command_max_error_rad=worst, relief_max_error_mm=float(relief_error))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    print(json.dumps(replay_warp(p.parse_args().folder), allow_nan=False))
