"""One paused MuJoCo world. Only act() advances time. Logs are local, not MCP resources."""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2 import drives

from coforobo.control.controller import Controller
from coforobo.control.dex3 import Dex3Skin
from coforobo.control.fusion import WEIGHTS
from coforobo.control.proprio import JOINTS, SensorBus
from coforobo.env.demo import reset_scene
from coforobo.env.station import StationCycle
from coforobo.perception.head_camera import COLS, ROWS, capture
from coforobo.policy.pickup_bc import place
from coforobo.rendering import head_renderer
from coforobo.scene.grind import CycleError
from coforobo.scene.grinder_fork import VERSION as FORK
from coforobo.scene.pickup import SCENE

from . import depth, tamper
from .hand import Hand, contact_n
from .portafilter import SOURCE, VERSION, scene
from .views import InspectionCamera, object_pose


class Cycle(StationCycle):
    def __init__(self, model, initial, controller):
        super().__init__(model, {'init': lambda _: initial}, initial_path='init')
        self.contacts_by_id[model.geom('tamper_base').id] = 'tamper_base'
        self.contacts_by_id[model.geom('fork_b').id] = 'fork'
        self.controller = controller
        self.bus = SensorBus(model)
        self.skin = Dex3Skin(model)

    def command(self, desired, speed):
        return self.controller.command(self.bus.read(self.data.sensordata), desired, speed)


def lifted(trace, start_z):
    """Independent pickup judge. All inputs refer to the beginning of the same solver step."""
    q = trace['qpos'][-1]
    return bool(q[55]-start_z > .110 and 1-2*(q[57]**2+q[58]**2) >= np.cos(np.deg2rad(3))
                and trace['grip_n'][-1].min() > .5 and trace['mat_n'][-1] < .1
                and trace['fork_n'][-1] < .25)


def save_json(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False, ensure_ascii=False)


class Episode:
    def __init__(self, folder: Path, seed: int):
        self.folder, self.seed = folder, seed
        self.tick = self.held = self.best = 0
        self.failure = self.result = None
        self.model = model = scene(fork=FORK)
        legacy_kp = model.actuator_gainprm[:, 0].copy()
        legacy_kd = -model.actuator_biasprm[:, 2].copy()
        drives.apply(model)
        pose = reset_scene(seed)
        place(model, pose[:3])
        controller = Controller()
        drives.sync_servo(model, controller.servo)
        controller.servo.enable_teacher_feedforward(legacy_kp, legacy_kd)
        self.hand = Hand(controller.state.model)
        initial = model.qpos0.copy()
        initial[:52] = self.hand.target
        from coforobo.physics import SplitStep
        self.cycle = Cycle(model, initial, controller)
        self.cycle.physics = SplitStep(deterministic=True)
        if (model.opt.timestep != .001 or model.nq != 67 or model.joint('portafilter').qposadr.item() != 53
                or model.joint('tamper_free').qposadr.item() != 60):
            raise ValueError('Expected 1 kHz H2 pickup world')
        self.start_z = initial[55]
        self.camera = mj.MjData(model)  # forward() must not perturb the solver or sensor latches
        self.renderer = head_renderer(model)
        self.frame_tick = -1
        self.depth_m = np.full((ROWS, COLS), np.nan, dtype='f')
        self.depth_valid = np.zeros((ROWS, COLS), dtype=bool)
        self.camera.qpos[:] = initial
        mj.mj_forward(model, self.camera)
        self.view = InspectionCamera(model, self.camera)
        self.computations_left = 6
        (folder/'frames').mkdir(parents=True, exist_ok=False)
        save_json(folder/'initial.json', dict(seed=seed, scene=pose.tolist(), qpos=initial.tolist(), portafilter=VERSION,
                  tamper=tamper.VERSION, fork=FORK, drives='unitree_rl_lab/teacher_ff',
                  teacher_inputs=['external_camera', 'object_pose', 'stereo_depth'],
                  mujoco=mj.__version__, physics=self.cycle.physics.provenance(), sensor_order=JOINTS, dt=.001, camera_period_ms=100,
                  actuator_order=[model.actuator(i).name for i in range(model.nu)],
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (SCENE, SCENE.parent/'wbc_pickup_h2.xml', WEIGHTS, SOURCE)}))

    def frame(self):
        if self.frame_tick != self.tick:
            d = self.camera
            d.qpos[:] = self.cycle.data.qpos
            d.qvel[:] = self.cycle.data.qvel
            mj.mj_forward(self.model, d)
            self.pair = capture(self.renderer, d)
            self.depth_m, self.depth_valid = depth.estimate(self.pair)
            np.savez_compressed(self.folder/'frames'/f'{self.tick:06d}.npz', rgb=self.pair.rgb,
                                origins=self.pair.origins, rotations=self.pair.rotations,
                                depth_m=self.depth_m, depth_valid=self.depth_valid)
            self.frame_tick = self.tick
        return self.pair

    def observation(self, preview_mm=None):
        pair = self.frame()
        raw, visible, camera = self.view.render(self.camera, pair, preview_mm, tick=self.tick,
                                                depth=self.depth_m, valid=self.depth_valid)
        packet = self.cycle.bus.read(self.camera.sensordata)
        q = self.hand.target.copy()
        estimator = self.cycle.controller.state
        q[estimator.joints] = packet.q[estimator.order]
        tcp, _ = self.hand.fk(q)
        info = dict(camera=camera, depth=depth.stats(self.depth_m, self.depth_valid),
                    depth_units='m', object_pose=object_pose(self.model, self.camera),
                    target_mm=(self.hand.tcp*1000).round(2).tolist(),
                    encoder_tcp_nominal_base_mm=(tcp*1000).round(2).tolist(),
                    finger_rad=q[self.hand.fingers].round(4).tolist(),
                    pitch_deg=round(float(np.rad2deg(q[self.hand.pitch])), 2),
                    touch_N=contact_n(packet.touch).round(3).tolist(),
                    cells_N=packet.touch[0].round(3).tolist())
        return info, visible, raw

    def observe(self):
        info, visible, _ = self.observation()
        return info, [visible]

    def depth_arrays(self):
        self.frame()
        return self.depth_m, self.depth_valid

    def preview(self, block):
        xyz, rot = self.hand.fk(block[-1])
        info, visible, _ = self.observation(xyz*1000)
        return dict(target_mm=(xyz*1000).round(2).tolist(), rotation=rot.round(4).tolist(),
                    camera=info['camera']), [visible]

    def act(self, block, stop_n):
        if self.result or self.failure or self.tick+len(block) > 30000:
            raise ValueError('Terminal episode or 30 s limit. Finish or reset.')
        if stop_n is not None and not 0 < stop_n <= 50:
            raise ValueError('stop_n must be in (0,50] N')
        cycle, data = self.cycle, self.cycle.data
        start = self.tick
        path = self.folder/f'step_{start:06d}'
        path.mkdir()
        np.save(path/'planned.npy', block[:, cycle.pos])
        target = self.model.qpos0.copy()
        peaks = np.zeros(4)
        reason = 'completed'
        tau_ff = []
        try:
            for q in block:
                if self.tick % 100 == 0:
                    self.frame()
                target[:52] = q
                try:
                    problem = cycle.step(target)
                except CycleError as error:
                    # Contact whitelist fires after mj_step2, before StationCycle logs this row.
                    if not str(error).startswith('Unexpected contact'):
                        raise
                    problem = 'Unexpected contact'
                tau_ff.append(cycle.controller.tau_ff.copy())
                self.hand.target = q.copy()
                self.tick += 1
                cycle.bus.latch(data.sensordata, cycle.skin.sample(data))
                forces = contact_n(cycle.bus.last_touch)
                peaks = np.maximum(peaks, forces)
                if problem:
                    self.failure = problem
                    reason = 'physical_failure'
                    break
                self.held = self.held+1 if lifted(cycle.trace, self.start_z) else 0
                self.best = max(self.best, self.held)
                if stop_n is not None and forces.max() >= stop_n:
                    reason = 'contact'
                    break
        except Exception:
            self.failure = 'Interrupted simulation'
            raise
        finally:
            # Flush per call, even on forbidden contact. Keep actual ctrl separate from targets.
            cycle.controller.save(path/'telemetry.npz')
            applied = list(cycle.trace['ctrl'])
            if self.tick-start > len(applied):
                applied.append(data.ctrl.copy())
            np.savez_compressed(path/'world.npz', **cycle.trace, applied=applied,
                                tau_ff=np.asarray(tau_ff) if tau_ff else np.zeros((0, 0)),
                                end_qpos=data.qpos, end_qvel=data.qvel, end_touch=cycle.bus.last_touch,
                                start_tick=start, end_tick=self.tick)
            cycle.trace.clear()
            cycle.controller.history.clear()
            self.hand.tcp, self.hand.rotation = self.hand.fk(self.hand.target)
        return dict(start_tick=start, end_tick=self.tick, stop=reason, peak_N=peaks.round(3).tolist())

    def finish(self, status, note):
        if self.result is not None:
            raise ValueError('Episode already finalized')
        self.result = dict(criterion='pickup-v1', status=status, ticks=self.tick, note=note,
                           failure=self.failure, longest_hold_ms=self.best, final_hold_ms=self.held,
                           success=status == 'finished' and not self.failure and self.held >= 1000)
        save_json(self.folder/'result.json', self.result)
        return self.result

    def close(self):
        if self.result is None:
            self.finish('aborted', '')
        self.view.renderer.close()
        self.renderer.close()
