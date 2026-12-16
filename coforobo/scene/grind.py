"""Contact-gated bimanual dosing cycle. Run with: uv run python grind.py"""


from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping

import mujoco as mj
import numpy as np

from coforobo.physics import SplitStep
from coforobo.scene.cycle_scene import ROLLOUT, build
from coforobo.scene.motion import plan
from coforobo.types import ContactPair


class CycleError(RuntimeError):
    """The simulated state did not satisfy a phase guard."""


class PhaseTimeout(CycleError):
    """The motion ended, but the phase guard never stayed true long enough."""

    def __init__(self, phase: str, time: float) -> None:
        self.phase = phase
        super().__init__(f"Timeout waiting for {phase} at {time:.3f}s")


def forces(model: mj.MjModel, data: mj.MjData) -> tuple[float, float]:
    """The fork and index pad are the only intended contact pairs."""
    support = press = 0.
    wrench = np.empty(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        a, b = contact.geom
        pair = {model.geom(a).name, model.geom(b).name}
        mj.mj_contactForce(model, data, i, wrench)
        if pair == {"basket_base", "fork"}:
            support += wrench[0]
        elif pair == {"cap", "finger_pad"}:
            press += wrench[0]
        else:
            names = [model.geom(g).name or model.body(model.geom_bodyid[g]).name for g in (a, b)]
            raise CycleError(f"Unexpected contact at {data.time:.3f}s: {names}")
    return support, press


class Cycle:
    def __init__(self, model: mj.MjModel, paths: Mapping[str, Callable[[float | np.ndarray], np.ndarray]], initial_path: str="insert") -> None:
        self.model = model
        self.paths = paths
        self.data = mj.MjData(model)
        self.physics = SplitStep()
        self.dt = model.opt.timestep
        # Actuator order differs from joint order, particularly in the hands.
        joints = model.actuator_trnid[:, 0]
        self.pos = model.jnt_qposadr[joints]
        self.vel = model.jnt_dofadr[joints]
        self.kp = model.actuator_gainprm[:, 0]
        self.kv = -model.actuator_biasprm[:, 2]
        self.prev = paths[initial_path](0)[self.pos]
        self.data.qpos[self.pos] = self.prev  # initialization only
        self.trace = defaultdict(list)
        self.dose = 0.
        self.press_time = 0.
        self.latched = False

    def command(self, desired: np.ndarray, speed: np.ndarray) -> np.ndarray:
        return desired + (self.data.qfrc_bias[self.vel] + self.kv * speed) / self.kp

    def contacts(self, phase: str) -> ContactPair:
        return forces(self.model, self.data)

    def step(self, phase: str, target: np.ndarray) -> bool | str | None:
        m, d = self.model, self.data
        self.physics.begin(m, d)
        desired = target[self.pos]
        speed = (desired - self.prev) / self.dt
        ctrl = self.command(desired, speed)
        d.ctrl[:] = np.clip(ctrl, *m.actuator_ctrlrange.T)
        self.prev = desired
        # Positions and contact forces belong to the beginning of this step.
        qpos, qvel = d.qpos.copy(), d.qvel.copy()
        travel = d.joint("travel").qpos.item()
        self.physics.finish(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise CycleError(f"Invalid simulation at {d.time:.3f}s")
        support, press = self.contacts(phase)
        if press > 0 and phase not in ("push", "release"):
            raise CycleError(f"Out-of-sequence switch contact during {phase}")
        basket = d.body("basket")
        xyz = basket.xpos.copy()
        level = basket.xmat[8] > np.cos(np.deg2rad(3))
        aligned = np.linalg.norm(xyz - d.site("dose_target").xpos) < .006
        seated = support > .25 and aligned and level
        if phase in ("reach", "push", "release", "retract", "grind") and not seated:
            raise CycleError(f"Lost fork support during {phase} at {d.time:.3f}s")
        if support > 12 or press > 6:
            raise CycleError(f"Excess contact force at {d.time:.3f}s")
        if phase == "push" and seated and travel >= .004 and press > .2:
            self.press_time += self.dt
            if self.press_time >= .08:
                self.latched = True
        else:
            self.press_time = 0.
        if self.latched and self.dose < 1:
            if not seated:
                raise CycleError("Basket removed during dosing")
            self.dose = min(1., self.dose + self.dt / 3.5)

        mat = d.geom("mat")
        delta = xyz - mat.xpos
        footprint = np.abs(delta[:2]) + .043 <= m.geom("mat").size[:2]
        steady = (np.all(footprint) and .09 < delta[2] < .18 and level
                  and np.max(np.abs(qvel)) < .015)
        # Saved at the solver rate, including the actual motor commands.
        for name, value in dict(phase=phase, qpos=qpos, qvel=qvel, ctrl=d.ctrl.copy(),
                                basket_xyz=xyz, travel=travel, fork_n=support, pad_n=press,
                                dose=self.dose, steady=steady).items():
            self.trace[name].append(value)
        return bool({
            "seat": seated, "push": self.latched, "release": travel < .0005 and press == 0,
            "grind": self.dose == 1, "lift": support == 0, "hold": steady,
        }.get(phase, True))

    def move(self, phase: str, seconds: float, *, path: str | None = None,
             reverse: bool = False, hold: bool = False, dwell: float = 0.) -> None:
        ref = self.paths[path or phase]
        steps = round(seconds / self.dt)
        stable = 0.
        for i in range(steps + round((dwell + .75) / self.dt)):
            progress = 1. if hold else min(i / steps, 1.)
            target = ref(1 - progress if reverse else progress)
            if self.step(phase, target):
                stable += self.dt
                if i >= steps and stable >= dwell:
                    return
            else:
                stable = 0.
        raise PhaseTimeout(phase, self.data.time)

    def run(self) -> dict[str, np.ndarray]:
        self.move("insert", 3.4)
        self.move("seat", .42, dwell=.15)
        self.move("reach", 1.95)
        self.move("push", .55, dwell=.15)
        self.move("release", .50, path="push", reverse=True)
        self.move("retract", 1.95, path="reach", reverse=True)
        self.move("grind", 1.0, path="seat", hold=True)
        self.move("lift", .42, path="seat", reverse=True)
        self.move("withdraw", 3.4, path="insert", reverse=True)
        self.move("center", .8)
        self.move("hold", 1.5, path="center", hold=True, dwell=1.5)
        return {key: np.asarray(values) for key, values in self.trace.items()}


def main() -> None:
    model = build()
    paths = plan(model)
    result = Cycle(model, paths).run()
    dt = model.opt.timestep
    np.savez_compressed(ROLLOUT, allow_pickle=True, dt=dt, **result)
    print(f"{len(result['phase']) * dt:.2f} s | peak travel {result['travel'].max()*1000:.2f} mm | "
          f"peak pad force {result['pad_n'].max():.2f} N | dose {result['dose'][-1]:.0%}")
    print("Final basket XYZ (m):", result["basket_xyz"][-1].round(5))
    print(ROLLOUT)
