"""Low-level controller isolated from the simulated world."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from coforobo.control.estimator import StandingH2
from coforobo.control.fusion import WEIGHTS, Fusion
from coforobo.control.policy import EARLY
from coforobo.control.proprio import Packet
from coforobo.control.seat_support import SeatSupport
from coforobo.control.servo import Servo


class Controller:
    def __init__(self, *, enabled: bool = True, weights: Path | str = WEIGHTS) -> None:
        self.state = StandingH2()
        self.fusion = Fusion(weights, enabled=enabled)
        self.servo = Servo(self.state.model, EARLY.cap_mm, observer=self.fusion)
        self.tau_ff = np.zeros(len(self.servo.kp))
        self.seat_support: SeatSupport | None = None
        self.capture: Callable[[Packet,np.ndarray],None] | None = None
        self.history: list[tuple[Packet, np.ndarray, np.ndarray, float, float, float,
                                  np.ndarray, np.ndarray, np.ndarray]] = []

    def command(self, packet: Packet, desired: np.ndarray, speed: np.ndarray) -> np.ndarray:
        robot = self.state.update(packet)
        self.fusion.observe(packet, self.state.wrench)
        self.servo.preload = (self.seat_support.update(packet,desired[self.servo.arms[0][0]])
                              if self.seat_support is not None else 0.)
        command = self.servo.command(desired, speed, robot.qpos, robot.qvel, robot.qfrc_bias)
        self.tau_ff = self.servo.tau_ff.copy()
        if self.capture is not None:
            self.capture(packet,desired)
        else:
            self.history.append((packet, robot.qpos[:7].copy(), self.state.wrench.copy(),
                                 self.fusion.estimate_N, self.fusion.extra_mm, self.servo.relief*1000,
                                 desired.copy(), speed.copy(), command.copy()))
        return command

    def save(self, path: Path | str) -> None:
        if self.capture is not None:
            raise ValueError('Controller data went to the external capture sink')
        if not self.history:
            return
        packets, base, wrench, net, extra, relief, desired, speed, commands = zip(*self.history)
        channels = {k: np.stack([getattr(p, k) for p in packets]) for k in Packet.__annotations__}
        with Path(path).open('xb') as f:
            np.savez_compressed(f, allow_pickle=True, **channels, base=base, wrench=wrench, estimate_N=net,
                                extra_mm=extra, relief_mm=relief, desired=desired, speed=speed,
                                command=commands, enabled=self.fusion.enabled_fusion,
                                weights=self.fusion.fusion_weights, dt=.001)
