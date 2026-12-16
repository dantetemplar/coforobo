"""Pi/MCP operator for the heel-free H2 barista cell.

Free robot primitives (no teacher trajectories or staged IK paths) plus
multi-view inspection cameras, onboard stereo depth and an isolated Python
calculation tool.  The teacher chooses every motion itself from images,
robot sensors and a persistent Python session; the server only enforces robot limits,
slew, collision/contact judges and records the physical episode.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import cv2
import mujoco as mj
import numpy as np
from coforobo_h2 import drives
from mcp.server.fastmcp import FastMCP, Image
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent
from scipy.spatial.transform import Rotation

from coforobo.audit.bare_score import evaluate as evaluate_bare
from coforobo.env.bare import VERSION, BareCell, BareStation
from coforobo.policy.pickup_bc import park
from coforobo.rendering import Eyes, SurfaceView
from coforobo.scene.motion import ik, smooth_path
from coforobo.scene.pickup_motion import OPEN, PINCH, TOUCH, arm_bounds
from coforobo.scene.retarget import ARM
from coforobo.teacher.palm_press import OPEN as RIGHT_OPEN
from coforobo.teacher.palm_press import WRAP as RIGHT_WRAP
from coforobo.util import save

from . import depth
from .cell import MODEL
from .launch import index_calls
from .notebook import Notebook
from .oracle import oracle_state
from .views import InspectionCamera

HORIZON_MS = 70000
RECOVERIES = 24
TCP = {'left': np.array([.094, -.074, 0.]), 'right': np.array([.100, .0365, 0.])}
LINK = {'left': 'left_hand_mount', 'right': 'right_hand_mount'}
FINGER_NAMES = ('thumb_0', 'thumb_1', 'thumb_2', 'middle_0', 'middle_1', 'index_0', 'index_1')
KINDS = ('twist_left', 'twist_right', 'hold', 'look', 'waist', 'move_left', 'shift_left', 'move_right', 'shift_right',
         'fingers_left', 'joints_left', 'fingers_right', 'joints_right', 'joints_all')
TASK = Path(__file__).with_name('task.md').read_text(encoding='utf-8')

# Primitive → required number of values and optional bounds.
PRIMITIVES: dict[str, tuple[int, list[tuple[float, float]] | None]] = {
    'twist_left': (6, [(-200., 200.)]*3 + [(-90., 90.)]*3),
    'twist_right': (6, [(-200., 200.)]*3 + [(-90., 90.)]*3),
    'hold': (0, None),
    'look': (1, [(-15., 48.)]),
    'waist': (3, [(-35., 35.), (-20., 20.), (-15., 45.)]),
    'move_left': (4, [(-500., 800.), (-700., 700.), (200., 1800.), (-180., 180.)]),
    'shift_left': (3, [(-200., 200.), (-200., 200.), (-200., 200.)]),
    'move_right': (4, [(-500., 800.), (-700., 700.), (200., 1800.), (-180., 180.)]),
    'shift_right': (3, [(-200., 200.), (-200., 200.), (-200., 200.)]),
    'fingers_left': (1, [(0., 1.)]),
    'joints_left': (7, None),
    'fingers_right': (1, [(0., 1.)]),
    'joints_right': (7, None),
    'joints_all': (45, None),
}


@dataclass
class Checkpoint:
    """Single-use fork. Share only models and append-only logs, never live solver data."""

    cell: BareCell
    model_arrays: dict[str, np.ndarray]
    streams: list[tuple[list, int]]
    robot_q: np.ndarray
    tick: int
    action_count: int

    @classmethod
    def capture(cls, run: BareRun) -> Checkpoint:
        c = run.cell
        fusion = c.controller.fusion
        logs = [*c.trace.values(), c.fields, c.powder.particle_frames, c.controller.history,
                fusion.samples, fusion.trace, fusion.requests]
        memo = {id(obj): obj for obj in (c.model, run.robot, *logs)}
        saved = copy.deepcopy(c, memo)
        # deepcopy leaves the read_touch closure bound to the old Fusion.
        observer = saved.controller.fusion
        observer.read = lambda: observer.packet.touch
        # Cell.payload, Grounds.apply and SurfaceView mutate the shared model.
        arrays = {key: getattr(c.model, key).copy() for key in (
            'body_mass', 'body_ipos', 'body_inertia', 'geom_contype', 'geom_size', 'geom_rgba')}
        return cls(saved, arrays, [(log, len(log)) for log in logs], run.robot_q.copy(), run.tick, len(run.actions))

    def restore(self, run: BareRun) -> None:
        for key, values in self.model_arrays.items():
            getattr(run.model, key)[:] = values
        for log, length in self.streams:
            del log[length:]
        run.cell, run.bed = self.cell, self.cell.powder
        run.robot_q, run.tick = self.robot_q, self.tick
        del run.nominal[self.tick:]
        del run.actions[self.action_count:]
        run.failure = None


class BareRun:
    """One paused bare-cell world with robot-only primitives and recording."""

    def __init__(self, folder: Path, seed: int) -> None:
        if not 0 <= seed < 10**9:
            raise ValueError('Development scenes only')
        self.folder, self.seed = folder, seed
        self.cfg = BareStation.draw(seed)
        self.model, self.bed = self.cfg.build()
        legacy_kp = self.model.actuator_gainprm[:, 0].copy()
        legacy_kd = -self.model.actuator_biasprm[:, 2].copy()
        drives.apply(self.model)
        initial = park(self.model)
        initial[self.model.joint('head_pitch_joint').qposadr.item()] = .82
        self.initial = initial
        from coforobo.physics import SplitStep
        self.cell = BareCell(self.cfg, self.model, self.bed, initial)
        self.cell.physics = SplitStep(deterministic=True)
        drives.sync_servo(self.model, self.cell.controller.servo)
        self.cell.controller.servo.enable_teacher_feedforward(legacy_kp, legacy_kd)
        self.robot = self.cell.controller.state.model
        self.robot_q = initial[:52].copy()
        self.finger_adr = {
            side: [self.robot.joint(f'{side}_hand_{n}_joint').qposadr[0] for n in FINGER_NAMES]
            for side in ('left', 'right')
        }
        self.arm_adr = {side: [self.robot.joint(f'{side}_{n}_joint').qposadr[0] for n in ARM]
                        for side in ('left', 'right')}
        self.actuator_adr = self.robot.jnt_qposadr[self.robot.actuator_trnid[:, 0]]
        self.limits = self.robot.jnt_range[1:]
        self.eyes = Eyes(self.model)
        self.camera: InspectionCamera | None = None
        self.view = 'collage'
        self.view_kwargs: dict[str, Any] = {}
        self.tick = 0
        self.failure: str | None = None
        self.nominal: list[np.ndarray] = []
        self.actions: list[dict[str, Any]] = []
        self.closed = False
        self.notebook = Notebook()
        self.frame = None
        self.branch = 0
        self.checkpoints: deque[Checkpoint] = deque(maxlen=RECOVERIES)
        self.origin = Checkpoint.capture(self)

    @property
    def state(self) -> str:
        status = 'failed' if self.failure else 'free'
        return 'closed' if self.closed else f'{self.seed}:{self.tick}:{status}:b{self.branch}'

    def recovery_info(self) -> dict[str, int]:
        left = RECOVERIES - self.branch
        return dict(branch=self.branch, recoveries_left=left, undo_available=min(left, len(self.checkpoints)))

    def recover(self, kind: Literal['undo', 'restart']) -> None:
        if self.closed or self.branch >= RECOVERIES:
            raise ValueError('Episode closed or recovery budget exhausted')
        if not self.actions or (kind == 'undo' and not self.checkpoints):
            raise ValueError('No movement to undo or restart')
        checkpoint = self.origin if kind == 'restart' else self.checkpoints[-1]
        # Archive before truncation, even for a failed first step. Only finish writes episode/.
        dest = self.folder / 'branches' / f'b{self.branch:03d}'
        if os.getenv('COFOROBO_COMPACT_UNDO') == '1':
            dest.mkdir(parents=True, exist_ok=False)
            save(dest / 'discarded.json', dict(seed=self.seed, branch=self.branch, discarded=True,
                                                failure=self.failure, tick=self.tick, rewind_to_ms=checkpoint.tick,
                                                actions=self.actions, kind=kind))
        else:
            self._save_episode(dest, kind, discarded_to=checkpoint.tick)
        checkpoint.restore(self)
        self.branch += 1
        if kind == 'restart':
            self.checkpoints.clear()
            self.origin = Checkpoint.capture(self)
            self.set_view('collage')
        else:
            self.checkpoints.pop()
        if self.camera is not None:
            self.camera.renderer.close()
            self.camera = None

    def close(self) -> None:
        self.notebook.close()
        if self.camera is not None:
            self.camera.renderer.close()
            self.camera = None
        self.eyes.close()

    def _goal(self, q: np.ndarray) -> np.ndarray:
        goal = self.model.qpos0.copy()
        goal[:52] = q
        return goal

    def _fk(self, side: str, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        data = mj.MjData(self.robot)
        data.qpos[:] = self.robot_q if q is None else q
        mj.mj_kinematics(self.robot, data)
        body = data.body(LINK[side])
        rot = body.xmat.reshape(3, 3).copy()
        return body.xpos + rot @ TCP[side], rot

    def _check_and_run(self, q: np.ndarray, ms: int) -> None:
        if self.failure or self.closed:
            raise ValueError('Terminal episode')
        if not 1 <= ms <= 4000:
            raise ValueError('duration_ms must be in 1..4000')
        if self.tick + ms > HORIZON_MS:
            raise ValueError('Episode horizon exceeded')
        block = smooth_path([self.robot_q, q])(np.arange(1, ms + 1) / ms)
        self._apply_block(block)

    def _apply_block(self, block: np.ndarray) -> None:
        if not np.isfinite(block).all():
            raise ValueError('Non-finite movement')
        if np.any(block[:, 7:] < self.limits[:, 0] - 1e-8) or np.any(block[:, 7:] > self.limits[:, 1] + 1e-8):
            raise ValueError('Joint limit exceeded')
        if np.max(abs(np.diff(block, axis=0, prepend=self.robot_q[None]))) > .004:
            raise ValueError('Too fast (>4 rad/s); increase duration_ms')
        if self.branch < RECOVERIES:
            self.checkpoints.append(Checkpoint.capture(self))
        for row in block:
            goal = self._goal(row)
            self.nominal.append(goal[self.cell.pos].copy())
            try:
                error = self.cell.step(goal)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                self.failure = str(exc)
                raise ValueError(self.failure) from exc
            self.robot_q = row.copy()
            self.tick += 1
            if error:
                self.failure = str(error)
                raise ValueError(self.failure)

    def _arm_path(self, side: str, target: np.ndarray, yaw_deg: float, ms: int,
                  relative: bool = False, rotation_deg: np.ndarray | None = None) -> None:
        q = self.robot_q.copy()
        start, start_rot = self._fk(side, q)
        target_xyz = start + target * .001 if relative else target * .001
        length = float(np.linalg.norm(target_xyz - start))
        if length > .200 and relative:
            raise ValueError('Relative motion limited to 200 mm')
        if length > .6:
            raise ValueError('Absolute target too far from current TCP')
        rot = Rotation.from_euler('ZXY', [yaw_deg, 107, -90], degrees=True).as_matrix() if not relative else start_rot
        steps = max(1, int(np.ceil(length / .005)))
        poses = [q]
        seed = q.copy()
        bounds = arm_bounds(self.robot, side)
        if rotation_deg is not None:
            steps = max(steps, int(np.ceil(np.linalg.norm(rotation_deg) / 2.)))
        for fraction in np.linspace(0., 1., steps + 1)[1:]:
            xyz = start + fraction * (target_xyz - start)
            if rotation_deg is not None:
                rot = Rotation.from_rotvec(fraction * rotation_deg, degrees=True).as_matrix() @ start_rot
            solved = ik(self.robot, seed, side, LINK[side], xyz - rot @ TCP[side], rot,
                        bounds=bounds, orientation_weight=.06, seed_weight=.001)
            seed = q.copy()
            seed[self.arm_adr[side]] = solved[self.arm_adr[side]]
            poses.append(seed)
        curve = smooth_path(poses)(np.linspace(0., 1., steps + 1))
        # Resample the piecewise linear geometric path at 1 kHz.
        from scipy.interpolate import CubicSpline
        block = CubicSpline(np.linspace(0., 1., len(curve)), curve, axis=0)(np.linspace(0., 1., ms + 1))[1:]
        self._apply_block(block)

    def _fingers(self, side: str, closure: float, ms: int) -> None:
        q = self.robot_q.copy()
        if side == 'left':
            angles = [np.interp(closure, [0., .75, 1.], values) for values in zip(OPEN, TOUCH, PINCH)]
        else:
            angles = [RIGHT_OPEN[i] + closure * (RIGHT_WRAP[i] - RIGHT_OPEN[i]) for i in range(7)]
        q[self.finger_adr[side]] = angles
        self._check_and_run(q, ms)

    def _joints(self, side: str, values: list[float], ms: int) -> None:
        if len(values) != 7 or not np.isfinite(values).all():
            raise ValueError('joints expects seven finite radians')
        q = self.robot_q.copy()
        q[self.finger_adr[side]] = values
        self._check_and_run(q, ms)

    def _waist(self, values: list[float], ms: int) -> None:
        q = self.robot_q.copy()
        names = ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')
        for name, deg in zip(names, values, strict=True):
            adr = self.robot.joint(name).qposadr[0]
            q[adr] = np.deg2rad(deg)
        self._check_and_run(q, ms)

    def _joint_all(self, values: list[float], ms: int) -> None:
        if len(values) != 45 or not np.isfinite(values).all():
            raise ValueError('joints_all expects 45 finite radians')
        q = self.robot_q.copy()
        q[self.actuator_adr] = values
        self._check_and_run(q, ms)

    def plan(self, kind: str, values: list[float], ms: int) -> None:
        if kind not in PRIMITIVES:
            raise ValueError(f'Unknown kind {kind!r}; expected one of {KINDS}')
        if self.failure or self.closed:
            raise ValueError('Terminal episode')
        if not 1 <= ms <= 4000:
            raise ValueError('duration_ms must be in 1..4000')
        if self.tick + ms > HORIZON_MS:
            raise ValueError('Episode horizon exceeded')
        n, bounds = PRIMITIVES[kind]
        a = np.asarray(values, dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError(f'{kind} expects {n} finite values')
        if bounds is not None:
            for value, (lo, hi) in zip(a, bounds, strict=True):
                if not lo <= value <= hi:
                    raise ValueError(f'{kind} value {value} outside [{lo}, {hi}]')
        if kind == 'hold':
            block = np.tile(self.robot_q, (ms, 1))
            self._apply_block(block)
        elif kind == 'look':
            q = self.robot_q.copy()
            q[self.robot.joint('head_pitch_joint').qposadr[0]] = np.deg2rad(a[0])
            self._check_and_run(q, ms)
        elif kind == 'waist':
            self._waist(a.tolist(), ms)
        elif kind in ('move_left', 'move_right'):
            side = kind.split('_')[1]
            self._arm_path(side, a[:3], float(a[3]), ms, relative=False)
        elif kind in ('twist_left', 'twist_right'):
            self._arm_path(kind.split('_')[1], a[:3], 0., ms, relative=True, rotation_deg=a[3:])
        elif kind in ('shift_left', 'shift_right'):
            side = kind.split('_')[1]
            self._arm_path(side, a[:3], 0., ms, relative=True)
        elif kind in ('fingers_left', 'fingers_right'):
            side = kind.split('_')[1]
            self._fingers(side, float(a[0]), ms)
        elif kind in ('joints_left', 'joints_right'):
            side = kind.split('_')[1]
            self._joints(side, a.tolist(), ms)
        elif kind == 'joints_all':
            self._joint_all(a.tolist(), ms)

    def _pair(self) -> tuple[Any, Any, np.ndarray, np.ndarray]:
        pair = self.eyes.frame(self.cell.data.qpos, self.bed.surface(), self.cell.dose, self.tick, self.bed.particles())
        if self.camera is None:
            self.camera = InspectionCamera(self.cell.model, self.eyes.data)
            self.camera.renderer = SurfaceView(self.camera.renderer)
        self.camera.renderer.set(self.cell.model, self.bed.surface(), self.cell.dose, self.tick, self.bed.particles())
        depth_m, valid = depth.estimate(pair)
        return pair, self.eyes.data, depth_m, valid

    def _touch(self) -> tuple[list[list[float]], list[float]]:
        touch = self.cell.bus.last_touch
        try:
            groups = touch[:, :21].reshape(2, 3, 7).sum(2).round(2).tolist()
            palm = touch[:, 21:].sum(1).round(2).tolist()
            return groups, palm
        except Exception:
            return [[], []], []

    def feedback(self) -> dict[str, Any]:
        """Teacher-only measurements. No controller, future targets or physics steps."""
        c = self.cell
        status = dict(dose_fraction=float(c.dose), returned=bool(c.returned),
                      lost_fraction=float(c.powder.lost), coffee_fault=c.coffee_fault)
        if self.tick and not self.failure:
            w = c.trace
            start = self.actions[-1]['start_tick'] if self.actions else 0
            force = np.asarray(w['tool_forces'][start:])[:, 2, 2]
            air = np.asarray(w['qpos'][start:])[:, -5] - w['qpos'][0][-5]
            status.update(tamper_lift_mm=float(air[-1]*1000),
                          max_tamper_lift_mm=float(air.max()*1000),
                          min_bottom_N=float(min(w['base_n'][start:])),
                          min_grip_N=float(np.min(w['grip_n'][start:])),
                          bottom_N=float(w['base_n'][-1]), fork_N=float(w['fork_n'][-1]),
                          park_N=float(w['park_n'][-1]), grip_N=w['grip_n'][-1].tolist(),
                          press_N=float(force[-1]), peak_press_N=float(force.max()),
                          press_ms=int((force > .5).sum()),
                          spread_mm=float(c.powder.surface().std()*1000))
        return status

    def observe(self) -> tuple[dict[str, Any], list[np.ndarray]]:
        pair, data, depth_m, valid = self._pair()
        if self.view == 'collage':
            self.camera.configure('collage')
        elif self.view in ('stereo', 'depth'):
            self.camera.configure(self.view)
        else:
            self.camera.configure(self.view, **self.view_kwargs)
        raw, visible, meta = self.camera.render(
            data, pair, tick=self.tick, depth=depth_m if self.view == 'depth' else None,
            valid=valid if self.view == 'depth' else None)
        groups, palm = self._touch()
        left_tcp, _ = self._fk('left')
        right_tcp, _ = self._fk('right')
        info: dict[str, Any] = dict(
            seed=self.seed, tick=self.tick, tool=VERSION, view=self.view,
            drives='unitree_rl_lab/teacher_ff', failure=self.failure,
            camera=meta, depth_units='m', depth=depth.stats(depth_m, valid),
            tcp_left_mm=(left_tcp * 1000).round(2).tolist(),
            tcp_right_mm=(right_tcp * 1000).round(2).tolist(),
            finger_rad_left=self.robot_q[self.finger_adr['left']].round(4).tolist(),
            finger_rad_right=self.robot_q[self.finger_adr['right']].round(4).tolist(),
            pitch_deg=round(float(np.rad2deg(self.robot_q[self.robot.joint('head_pitch_joint').qposadr[0]])), 2),
            touch_N=groups, palm_N=palm,
            horizon_ms=HORIZON_MS, kinds=list(KINDS), feedback=self.feedback(),
        )
        # Use the exact pixels shown to the operator; another cell at the same
        # instant does not need another stereo render or SGBM pass.
        self.frame = (self.state, info, raw, pair.rgb, depth_m, valid)
        images = [cv2.resize(visible, (784, 560), interpolation=cv2.INTER_AREA)]
        if self.view == 'collage':
            info['collage_scale'] = images[0].shape[1] / raw.shape[1]
            images.append(pair.rgb[0])
        return info, images

    def set_view(self, view: str, **kwargs: Any) -> None:
        if view not in ('collage', 'top', 'oblique', 'side', 'stereo', 'depth'):
            raise ValueError('Unknown camera view')
        self.view, self.view_kwargs = view, {k: v for k, v in kwargs.items() if v is not None}

    def oracle(self) -> dict[str, Any]:
        return oracle_state(self)

    def compute(self, code: str, *, reset: bool = False) -> tuple[dict[str, Any], list[np.ndarray]]:
        if self.closed:
            raise ValueError('Episode closed')
        if self.frame is None or self.frame[0] != self.state:
            self.observe()
        state, info, *arrays = self.frame
        obs = dict(info, state=state, **self.recovery_info(), oracle=self.oracle())
        return self.notebook.execute(code, obs, *arrays, reset=reset)

    def act(self, kind: str, values: list[float], duration_ms: int, reason: str) -> dict[str, Any]:
        if self.closed or self.failure:
            raise ValueError('Episode terminal')
        if not isinstance(duration_ms, int):
            raise ValueError('duration_ms must be an integer')
        start = self.tick
        try:
            self.plan(kind, values, duration_ms)
        finally:
            # Planning errors have not executed anything and must not consume undo.
            if self.tick != start or self.failure:
                self.actions.append(dict(kind=kind, values=list(values), duration_ms=duration_ms,
                                         start_tick=start, end_tick=self.tick, reason=reason[:600]))
        return dict(start_tick=start, end_tick=self.tick, failure=self.failure)

    def _save_episode(self, dest: Path, note: str, *, discarded_to: int | None = None) -> dict[str, Any]:
        n = self.tick
        dest.mkdir(parents=True, exist_ok=False)
        world = {k: np.asarray(v[:n]) for k, v in self.cell.trace.items()}
        world.update(self.cell.powder.particle_log())
        failure = self.failure
        info = dict(scope='mcp-bare-free', server='bare-free-2', tool=VERSION, seed=self.seed,
                    branch=self.branch, discarded=discarded_to is not None, rewind_to_ms=discarded_to,
                    domain=json.loads(json.dumps(asdict(self.cfg))), mujoco=mj.__version__,
                    physics=self.cell.physics.provenance(),
                    drives='unitree_rl_lab/teacher_ff', privileged='oracle-pose-1', actions=self.actions,
                    note=note[:2000], failure=failure, samples=n)
        with (dest / 'world.npz').open('xb') as f:
            np.savez_compressed(f, **world, nominal=np.asarray(self.nominal[:n]).reshape(n, self.model.nu),
                                unscored_nominal=np.asarray(self.nominal[n:]).reshape(-1, self.model.nu),
                                end_qpos=self.cell.data.qpos, end_qvel=self.cell.data.qvel,
                                fields=np.asarray(self.cell.fields), spill=self.cell.powder.lost,
                                final_surface=self.cell.powder.surface())
        self.cell.controller.save(dest / 'packets.npz')
        save(dest / 'initial.json', info)
        diagnosis = evaluate_bare(self.cell, failure or ('Discarded branch' if discarded_to is not None else None))
        save(dest / 'result.json', {'info': info, 'diagnosis': diagnosis})
        return diagnosis

    def record(self, note: str) -> dict[str, Any]:
        dest = self.folder / 'episode'
        diagnosis = self._save_episode(dest, note)
        save(self.folder / 'note.json', {'note': note[:2000], 'result': diagnosis})
        self.closed = True
        self.notebook.close()
        return {'saved': str(dest), 'failure': self.failure, 'samples': self.tick, 'diagnosis': diagnosis}


class BareLab:
    """MCP call logging wrapper for one bare episode."""

    def __init__(self, path: Path, seed: int) -> None:
        self.path, self.seed = path, seed
        self.number = 0
        self.run: BareRun | None = None
        self.calls = 0

    @property
    def state(self) -> str:
        return 'start' if self.run is None else self.run.state

    def log(self, **row: Any) -> None:
        with (self.path / 'events.jsonl').open('a') as out:
            print(json.dumps(dict(time_ns=time.time_ns(), state=self.state, **row),
                             ensure_ascii=False, default=str), file=out)

    def call(self, tool: str, args: dict[str, Any]) -> CallToolResult:
        self.path.mkdir(exist_ok=True, parents=True)
        self.calls += 1
        call_id = f'{self.calls:05d}-{uuid4().hex[:12]}'
        self.log(call_id=call_id, tool=tool, request=args)
        error = False
        images: list[np.ndarray] = []
        try:
            info, images = self.dispatch(tool, **args)
            error = 'error' in info
        except ValueError as exc:
            error = True
            info = dict(error=str(exc))
        files = []
        content = []
        for i, rgb in enumerate(images):
            name = f'{call_id}-{i}.png'
            data = cv2.imencode('.png', rgb[:, :, ::-1])[1].tobytes()
            (self.path / name).write_bytes(data)
            files.append(name)
            content.append(Image(data=data, format='png').to_image_content())
        result = dict(call_id=call_id, state=self.state, **info)
        if self.run and not self.run.closed:
            result.update(self.run.recovery_info(), failure=self.run.failure)
        self.log(call_id=call_id, response=result, images=files)
        content.insert(0, TextContent(type='text', text=json.dumps(result, ensure_ascii=False, default=str)))
        return CallToolResult(content=content, structuredContent=result, isError=error)

    def dispatch(self, tool: str, state: str | None = None, **args: Any) -> tuple[dict[str, Any], list[np.ndarray]]:
        if tool == 'report':
            (self.path / 'report.md').write_text(args['markdown'])
            return dict(saved=True), []
        if tool in ('reset', 'act', 'compute', 'finish', 'undo', 'restart', 'scene') and state != self.state:
            raise ValueError('Stale state, no action executed. Observe again.')
        if tool == 'reset':
            if self.number:
                raise ValueError('Use restart(state) to retry this scene before finish')
            if state != 'start':
                raise ValueError('Use state="start" for reset')
            self.number = 1
            self.run = BareRun(self.path, self.seed)
            return self.run.observe()
        if self.run is None:
            raise ValueError('Call reset(state="start") first.')
        if self.run.closed:
            raise ValueError('Episode closed; call report or start a new launch.')
        if tool in ('undo', 'restart'):
            self.run.recover(tool)
            return self.run.observe()
        if tool == 'observe':
            return self.run.observe()
        if tool == 'scene':
            result = dict(oracle=self.run.oracle(), feedback=self.run.feedback())
            if self.run.cell.powder.bound and not self.run.failure:
                result['audit'] = evaluate_bare(self.run.cell, None)
            return result, []
        if tool == 'camera':
            self.run.set_view(args['view'], azimuth_deg=args.get('azimuth_deg'),
                              elevation_deg=args.get('elevation_deg'), distance_mm=args.get('distance_mm'),
                              lookat_mm=args.get('lookat_mm'), axes=args.get('axes', True))
            return self.run.observe()
        if tool == 'compute':
            return self.run.compute(args['code'], reset=args.get('reset', False))
        if tool == 'act':
            info = self.run.act(args['kind'], args['values'], args['duration_ms'], args.get('reason', ''))
            obs, images = self.run.observe()
            return {**obs, **info}, images
        if tool == 'finish':
            result = self.run.record(args.get('note', ''))
            return result, []
        raise ValueError(f'Unknown tool {tool!r}')

    def close(self) -> None:
        if self.run is not None:
            if not self.run.closed:
                try:
                    self.run.record('aborted')
                except Exception:
                    pass
            self.run.close()
        self.run = None


def build_server(lab: BareLab, *, host: str = '127.0.0.1', port: int = 8000,
                 stateless_http: bool = False, disable_dns_rebinding: bool = False) -> FastMCP:
    security = TransportSecuritySettings(enable_dns_rebinding_protection=False) if disable_dns_rebinding else None
    server = FastMCP('H2 bare free barista', log_level='WARNING', host=host, port=port,
                     streamable_http_path='/mcp', stateless_http=stateless_http,
                     transport_security=security)

    @server.tool()
    async def reset(state: str) -> CallToolResult:
        """Initialize once with state="start". Use restart for the same scene before finish."""
        return lab.call('reset', dict(state=state))

    @server.tool()
    async def undo(state: str) -> CallToolResult:
        """Undo one executed act, including a collision, before finish. Use the latest state even on error."""
        return lab.call('undo', dict(state=state))

    @server.tool()
    async def restart(state: str) -> CallToolResult:
        """Return to tick 0 of this same scene before finish. Discarded attempts are logged separately."""
        return lab.call('restart', dict(state=state))

    @server.tool()
    async def observe() -> CallToolResult:
        """Current view, robot sensors/deep geometry, and available primitive kinds."""
        return lab.call('observe', {})

    @server.tool()
    async def camera(view: Literal['collage', 'top', 'oblique', 'side', 'stereo', 'depth'] = 'collage',
                     azimuth_deg: float | None = None, elevation_deg: float | None = None,
                     distance_mm: float | None = None, lookat_mm: list[float] | None = None,
                     axes: bool = True) -> CallToolResult:
        """Change view without advancing physics. collage: A top, B overview, C side, D end; stereo: raw pair; depth: metric map."""
        return lab.call('camera', dict(view=view, azimuth_deg=azimuth_deg, elevation_deg=elevation_deg,
                                       distance_mm=distance_mm, lookat_mm=lookat_mm, axes=axes))

    @server.tool()
    async def scene(state: str) -> CallToolResult:
        """Privileged exact state: mat frame, portafilter/tamper poses, grinder/fork/button, all 45 robot joints and link positions."""
        return lab.call('scene', dict(state=state))

    @server.tool()
    async def compute(state: str, code: str, reset: bool = False) -> CallToolResult:
        """Persistent Python. Each cell refreshes obs, rgb, tiles, Ps, left/right, depth and valid.
        Use np, cv2, SciPy, PIL, print, last expression, show(image). No call quota or physics steps.
        User variables survive actions, undo and restart. reset=True clears Python only, before running code.
        """
        return lab.call('compute', dict(state=state, code=code, reset=reset))

    @server.tool()
    async def act(state: str, kind: Literal['hold', 'look', 'waist', 'move_left', 'shift_left',
                                            'move_right', 'shift_right', 'fingers_left', 'joints_left',
                                            'fingers_right', 'joints_right', 'joints_all',
                                            'twist_left', 'twist_right'],
                  values: list[float], duration_ms: int, reason: str = '') -> CallToolResult:
        """One bounded robot command (1..4000 ms). See task.md for units and value counts."""
        return lab.call('act', dict(state=state, kind=kind, values=values, duration_ms=duration_ms,
                                    reason=reason[:600]))

    @server.tool()
    async def finish(state: str, note: str = '') -> CallToolResult:
        """Close this episode, save world/telemetry/result, return measured result."""
        return lab.call('finish', dict(state=state, note=note[:1500]))

    @server.tool()
    async def report(markdown: str) -> CallToolResult:
        """Save the experiment report after finish."""
        return lab.call('report', dict(markdown=markdown[:8000]))

    return server


def serve(folder: Path, seed: int, *, transport: str = 'stdio', host: str = '127.0.0.1', port: int = 8000) -> None:
    lab = BareLab(folder, seed)
    server = build_server(lab, host=host, port=port)
    try:
        if transport == 'stdio':
            server.run(transport='stdio')
        elif transport in ('http', 'streamable-http'):
            server.run(transport='streamable-http')
        else:
            raise ValueError(f'Unsupported transport {transport!r}')
    finally:
        lab.close()

def launch(folder: Path, seed: int, check: bool = False) -> None:
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / '.pi').mkdir()
    server = dict(command=sys.executable, args=['-m', 'mcp_flow.bare', str(folder), str(seed), '--serve'],
                  cwd=str(Path(__file__).resolve().parents[1]), exposure='direct', timeout=600,
                  env=dict(MUJOCO_GL='egl', COFOROBO_ROBOT='h2', OPENBLAS_NUM_THREADS='1',
                           OMP_NUM_THREADS='1'))
    save(folder / '.pi/mcp.json', dict(mcpServers={'h2': server}))
    save(folder / 'request.json', dict(seed=seed, model=MODEL, scopes='mcp-bare-free', privileged='oracle-pose-1', check=check))
    (folder / 'task.md').write_text(TASK, encoding='utf-8')
    if check:
        subprocess.run(['pi', 'mcp', 'list'], cwd=Path(__file__).resolve().parents[1], check=True,
                       env=dict(os.environ, PI_CODING_AGENT_DIR=str(folder / '.pi'), PI_OFFLINE='1'))
        return
    cmd = ['pi', '--approve', '--no-extensions', '-e', 'builtin:mcp', '--no-skills', '--no-context-files',
           '--no-prompt-templates', '--tools', 'mcp__h2__*', '--session-dir', str(folder / 'sessions'),
           '--system-prompt', 'Operate one local simulated H2 using only h2 MCP tools. No parallel actions.',
           '--model', MODEL, '--thinking', 'low', '-p', TASK]
    discovery = Path.home() / '.pi/agent/extensions/router-autodiscovery.ts'
    if discovery.is_file():
        cmd[2:2] = ['-e', str(discovery)]
    try:
        subprocess.run(cmd, cwd=folder, check=True, timeout=3600)
    finally:
        index_calls(folder)
    if not (folder / 'note.json').exists():
        raise ValueError('Pi session incomplete')
    print(json.dumps(json.loads((folder / 'note.json').read_text())['result'], indent=2,
                     ensure_ascii=False, default=str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--transport', choices=['stdio', 'http', 'streamable-http'], default='stdio')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.serve:
        serve(args.folder, args.seed, transport=args.transport, host=args.host, port=args.port)
    else:
        launch(args.folder, args.seed, args.check)
