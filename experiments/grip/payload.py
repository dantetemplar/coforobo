"""Blind payload diagnostic: restart in a recorded grasp, then physically hold.

Not a new pickup. Trial mass is set at reset in the plant ONLY. The estimator
has a robot-only model, receives encoder/torque/IMU packets, and never sees mass.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.controller import Controller
from experiments.common.dex3 import Dex3Skin
from experiments.common.fusion import FOLDER
from experiments.common.proprio import SensorBus
from experiments.common.replay_sensors import scene


def hold(start, rates, desired, grams):
    m = scene()
    basket = m.body('basket')
    basket.inertia[:] *= grams/(1000*basket.mass[0])
    basket.mass[0] = grams*.001
    d = mj.MjData(m)
    mj.mj_setConst(m, d)
    d.qpos[:] = start
    d.qvel[:] = rates
    controller = Controller()
    bus, skin = SensorBus(m), Dex3Skin(m)
    residual, forces, height = [], [], []
    for _ in range(2000):
        mj.mj_step1(m, d)
        packet = bus.read(d.sensordata)
        command = controller.command(packet, desired, np.zeros(45))
        d.ctrl[:] = np.clip(command, *m.actuator_ctrlrange.T)
        mj.mj_step2(m, d)
        bus.latch(d.sensordata, skin.sample(d))
        residual.append(controller.state.wrench[0, 2])
        forces.append(packet.touch[0, :21].reshape(3, 7).sum(1))
        height.append(d.body('basket').xpos[2])
    if d.warning.number.any() or not np.isfinite(residual).all():
        raise ValueError('Invalid hold simulation')
    # Only the offline evaluator knows whether the tool stayed at the initial height.
    retained = bool(np.min(forces[-500:]) > .5 and np.max(np.abs(height-start[55])) < .01)
    estimate = -1000*np.mean(residual[-500:])/9.81
    return dict(grams=grams, retained=retained, estimate_g=float(estimate) if retained else None,
                max_height_delta_mm=float(1000*np.max(np.abs(height-start[55]))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=FOLDER/'study_34265/00_push_fusion')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with np.load(args.source/'world.npz') as world, np.load(args.source/'telemetry.npz') as sensors:
        start, rates = world['qpos'][-1], world['qvel'][-1]
        desired = sensors['desired'][-1]
    results = [hold(start, rates, desired, mass) for mass in (240, 310, 380, 450, 520)]
    text = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            out.write(text)
    print(text)
