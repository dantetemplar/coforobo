"""Sensor-only policy interface for one continuous H2 episode, without the IK teacher."""


from __future__ import annotations

from collections import deque
from types import TracebackType
from typing import Self

import numpy as np

from coforobo.dataset import CHANNELS, distort, pack, unpack
from coforobo.env.cell import Cell, Domain
from coforobo.policy.pickup_bc import park
from coforobo.rendering import Eyes
from coforobo.types import JsonObject


class Environment:
    """The caller supplies 45 motor goals at 1 kHz or interpolated action chunks.

    At camera delivery, observation matches the IL schema. Latency is applied to
    agent observations, not the inner motor stabilizer. Failure is out of band.
    """
    domain_type = Domain
    plant = Cell
    horizon = 60000

    def __init__(self, seed: int, *, stress: str | None = None) -> None:
        cfg = self.domain_type.draw(seed, stress=stress)
        m, bed = cfg.build()
        initial = park(m)
        initial[m.joint('head_pitch_joint').qposadr.item()] = .82
        self._cell = self.plant(cfg, m, bed, initial)
        self._eyes = Eyes(m)
        self._rng = np.random.default_rng([seed, 313])
        self._sensors = deque(maxlen=100+cfg.lag_ms)
        self._pending = self._last = None
        self._tick = 0
        self.failure = None
        self._observe()

    def _observe(self) -> None:
        c, t = self._cell, self._tick
        cfg = c.domain
        if t % 100 == 0:
            rgb = self._eyes.frame(c.data.qpos, c.powder.surface(), c.dose, t, c.powder.particles()).rgb
            self._pending = unpack(pack(rgb, cfg.noise, self._rng))
        else:
            self._eyes.data.qpos[:] = c.data.qpos
        if t % 100 == cfg.rgb_lag_ms:
            self._last, self._pending = self._pending, None
        # Never use pre-step encoders left behind by mj_step2. The sensor bus
        # explicitly latches tau, accelerometers and pressure from the last step.
        scratch = self._eyes.data
        scratch.qvel[:] = c.data.qvel
        c.physics.begin(c.model, scratch)
        p = c.bus.read(scratch.sensordata)
        values = {k: getattr(p, k)[None].astype('f') for k in CHANNELS}
        distort(values, cfg.noise, self._rng)
        self._sensors.append(np.concatenate([values[k].ravel() for k in CHANNELS]))

    def observe(self) -> dict[str, np.ndarray | None]:
        c = self._cell
        history = np.maximum(0, len(self._sensors)-1-c.domain.lag_ms-np.arange(9, -1, -1)*10)
        return dict(rgb=None if self._last is None else self._last.copy(),
                    sensors=np.stack([self._sensors[i] for i in history]), previous=c.prev.astype('f'))

    def step(self, targets: np.ndarray) -> dict[str, np.ndarray | None]:
        if self.failure:
            raise RuntimeError('Episode terminated')
        c = self._cell
        values = np.asarray(targets, float)
        if values.shape == (45,):
            values = values[None]
        if values.ndim != 2 or not 1 <= len(values) <= 100 or values.shape[1] != 45 or not np.isfinite(values).all():
            raise ValueError('Expected 1..100 consecutive targets of 45 finite angles')
        lo, hi = c.model.actuator_ctrlrange.T
        if ((values < lo-1e-7) | (values > hi+1e-7)).any() or abs(np.diff(values, axis=0, prepend=c.prev[None])).max() > .004:
            raise ValueError('Motor target or slew outside bounds')
        for goal in values:
            target = np.zeros(c.model.nq)
            target[c.pos] = goal
            try:
                self.failure = c.step(target)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                self.failure = str(exc)
                raise
            self._tick += 1
            self._observe()
            if self._tick >= self.horizon and not self.failure:
                self.failure = 'Episode horizon'
            if self.failure:
                break
        return self.observe()

    def evaluate(self) -> JsonObject:
        """Out-of-band score for an external evaluator. Not returned to the policy."""
        from dataclasses import asdict

        from coforobo.audit.cell_score import assess
        c, n = self._cell, self._tick
        if self.failure or c.coffee_fault or not c.return_tick or not c.powder.bound:
            return dict(task_success=False, eligible=False, samples=n,
                        failure=self.failure or c.coffee_fault or 'Incomplete')
        world: JsonObject = {k: np.asarray(v) for k, v in c.trace.items()}
        world.update(dt=.001, interrupted=False, truth=np.asarray(c.domain.pose), initial_height=c.powder.initial,
                     loose=c.powder.h, spill=c.powder.lost, fields=np.asarray(c.fields))
        # Compare loose material after the stable return and before first contact, not stage labels.
        first = int(np.argmax(world['tamp_n'] > 0.))
        before = c.fields[min(c.return_tick//100, len(c.fields)-1)]
        after = c.fields[first//100]
        distribution = dict(before_mm=float(before.std()*1000), after_mm=float(after.std()*1000))
        info = dict(domain=asdict(c.domain), batch=asdict(c.domain.batch), return_tick=c.return_tick,
                    distribution=distribution)
        return assess(world, info)

    def close(self) -> None:
        self._eyes.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
             tb: TracebackType | None) -> None:
        self.close()
