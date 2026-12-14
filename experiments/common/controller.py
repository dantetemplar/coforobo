"""Low-level controller isolated from the simulated world."""
from pathlib import Path

import numpy as np

from coforobo.world.h2_servo import Servo
from experiments.common.estimator import StandingH2
from experiments.common.fusion import Fusion, WEIGHTS
from experiments.common.policy import EARLY
from experiments.common.proprio import Packet


class Controller:
    def __init__(self, *, enabled=True, weights=WEIGHTS):
        self.state = StandingH2()
        self.fusion = Fusion(weights, enabled=enabled)
        self.servo = Servo(self.state.model, EARLY.cap_mm, observer=self.fusion)
        self.history = []

    def command(self, packet: Packet, desired, speed):
        robot = self.state.update(packet)
        self.fusion.observe(packet, self.state.wrench)
        command = self.servo.command(desired, speed, robot.qpos, robot.qvel, robot.qfrc_bias)
        self.history.append((packet, robot.qpos[:7].copy(), self.state.wrench.copy(),
                             self.fusion.estimate_N, self.fusion.extra_mm, self.servo.relief*1000,
                             desired.copy(), speed.copy(), command.copy()))
        return command

    def save(self, path):
        if not self.history:
            return
        packets, base, wrench, net, extra, relief, desired, speed, commands = zip(*self.history)
        channels = {k: np.stack([getattr(p, k) for p in packets]) for k in Packet.__annotations__}
        with Path(path).open('xb') as f:
            np.savez_compressed(f, **channels, base=base, wrench=wrench, estimate_N=net,
                                extra_mm=extra, relief_mm=relief, desired=desired, speed=speed,
                                command=commands, enabled=self.fusion.enabled_fusion,
                                weights=self.fusion.fusion_weights, dt=.001)
