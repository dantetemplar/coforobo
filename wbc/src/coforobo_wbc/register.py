"""mjlab.tasks entry point for the floating-base H2 with articulated hands."""
from dataclasses import dataclass, fields, replace
from functools import lru_cache

import mujoco as mj
import torch
from coforobo_h2 import model as h2_model
from coforobo_h2 import params as h2
from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from wbc_mjlab.env.mdp.commands import MotionCommand, MotionCommandCfg
from wbc_mjlab.env.wbc_env_cfg import make_base_wbc_env_cfg
from wbc_mjlab.extension import WbcRobotSpec, register_wbc_extension
from wbc_mjlab.motion.robot_assets import RobotMotionSpec
from wbc_mjlab.presets.wbc import apply_wbc
from wbc_mjlab.robots.g1.rl_cfg import g1_wbc_rl_cfg
from wbc_mjlab.tasks.config import WbcTaskConfig

from . import (
    CLIP,
    FPS,
    HOLDER_XML,
    PICK_CLIP,
    PICK_ID,
    PICK_TASK,
    PICK_XML,
    PROJECT,
    ROBOT_ID,
    ROBOT_XML,
    STATION_XML,
    TASK,
)
from .library import offset
from .task import DoseCycle, coffee_state, end_of_clip, grip_loads

FEET = h2.FOOT_BODY_NAMES
ENDS = (*FEET, "left_wrist_yaw_link", "right_wrist_yaw_link", "basket", "right_hand_index_1_link")
BODIES = ("pelvis", "torso_link", "head_yaw_link", "left_knee_link", "right_knee_link",
          "left_elbow_link", "right_elbow_link", *ENDS)


@lru_cache(maxsize=4)
def pd_gains(xml):
    # Body joints follow the official drives table; Dex3 hand gains stay from XML.
    return h2_model.pd_gains(xml)


class H2Servos(XmlActuatorCfg):
    xml = ROBOT_XML

    @property
    def stiffness(self):
        return pd_gains(self.xml)[0]

    @property
    def damping(self):
        return pd_gains(self.xml)[1]


class PickupServos(H2Servos):
    xml = PICK_XML


def pickup_spec():
    return h2_model.spec(PICK_XML)


def holder_spec():
    return mj.MjSpec.from_file(str(HOLDER_XML))


def robot_spec():
    return h2_model.spec(ROBOT_XML)


def station_spec():
    return mj.MjSpec.from_file(str(STATION_XML))


def contact(name, tool, fixture, primary="robot", secondary="station", mode="geom"):
    return ContactSensorCfg(
        name=name, primary=ContactMatch(mode=mode, pattern=tool, entity=primary),
        secondary=ContactMatch(mode="geom", pattern=fixture, entity=secondary),
        fields=("found", "force"), reduce="netforce", num_slots=1,
    )


@requires_model_fields("body_pos")
def reset_scene(env, env_ids):
    # Allocate per-world positions before command sampling. Only a fixed
    # fixture translates; the internal slide mass and axis do not change.
    reset_scene_to_default(env, env_ids)


class CoffeeMotion(MotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        body = env.sim.mj_model.body("station/grinder")
        self.grinder = body.id
        self.locations = torch.tensor([offset(n) for n in self.motion.segment_names],
                                      device=env.device, dtype=torch.float32)
        self.locations += torch.as_tensor(body.pos[:2].copy(), device=env.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Pair the physical grinder with the sampled demonstration, including
        # in partial resets. Never shift the mat, button travel or robot origin.
        positions = self._env.sim.model.body_pos
        positions[env_ids, self.grinder, :2] = self.locations[self.trajectory_ids[env_ids]]


@dataclass(kw_only=True)
class CoffeeMotionCfg(MotionCommandCfg):
    def build(self, env):
        return CoffeeMotion(self, env)


def make_env(*, play=False, task_id=TASK):
    if task_id not in (TASK, PICK_TASK):
        raise ValueError(f"Unknown task: {task_id}")
    pickup = task_id == PICK_TASK
    servos = PickupServos if pickup else H2Servos
    cfg = make_base_wbc_env_cfg(use_reference_residual_action=True)
    cfg.scene.entities = {
        "robot": EntityCfg(
            spec_fn=pickup_spec if pickup else robot_spec,
            init_state=EntityCfg.InitialStateCfg(pos=(0., 0., h2.PELVIS_Z)),
            articulation=EntityArticulationInfoCfg(actuators=(servos(target_names_expr=(".*_joint",)),)),
        ),
        "station": EntityCfg(spec_fn=station_spec),
    }
    cfg.scene.num_envs = 1 if play else 16
    cfg.scene.sensors = (contact("fork_load", "basket_base", "fork", "holder" if pickup else "robot"),
                         contact("pad_load", "finger_pad", "cap"))
    if pickup:
        cfg.scene.entities["holder"] = EntityCfg(
            spec_fn=holder_spec, init_state=EntityCfg.InitialStateCfg(pos=(.37, .05, 1.065)),
        )
        cfg.scene.sensors += (contact("mat_load", "basket", "mat", "holder", mode="body"),)
        cfg.scene.sensors += tuple(contact(f"{digit}_load", f"left_hand_{digit}_1_link", "handle",
                                           secondary="holder", mode="body")
                                   for digit in ("middle", "index"))
        cfg.scene.sensors += (contact("thumb_load", "left_hand_thumb_2_link", "handle",
                                      secondary="holder", mode="body"),)
        cfg.observations["critic"].terms["grip"] = ObservationTermCfg(func=grip_loads)
    base = cfg.commands["motion"]
    motion = base if pickup else CoffeeMotionCfg(**{f.name: getattr(base, f.name) for f in fields(base) if f.init})
    cfg.commands["motion"] = motion
    motion.anchor_body_name = h2.ANCHOR_BODY
    ends = tuple("left_hand_mount" if pickup and n == "basket" else n for n in ENDS)
    motion.body_names = BODIES[:-len(ENDS)] + ends
    motion.motion_file = str(PICK_CLIP if pickup else CLIP)
    motion.debug_vis = False
    apply_wbc(cfg, motion_body_names=motion.body_names, ee_termination_bodies=ends)
    # A single stationary workstation: don't randomize the robot away from it.
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (0., 0.)
    motion.assistive_wrench_enabled = False
    motion.rsi = replace(motion.rsi, sampling_mode="start" if play or pickup else "uniform")
    cfg.events = {"reset_scene": EventTermCfg(func=reset_scene, mode="reset")}
    cfg.terminations.pop("keybody_ground_contact_force")
    cfg.terminations["clip_end"] = TerminationTermCfg(func=end_of_clip, time_out=True)
    for key in ("foot_slip", "angular_momentum", "anti_shake"):
        cfg.rewards.pop(key)
    for group in ("actor", "critic"):
        terms = cfg.observations[group].terms
        terms["base_ang_vel"].params["sensor_name"] = h2.IMU_SENSOR
    # Privileged sensor measurements belong in the critic. The actor keeps
    # the standard WBC observation layout for ONNX + tracking-params export.
    cfg.observations["critic"].terms["coffee"] = ObservationTermCfg(func=coffee_state)
    cfg.observations["actor"].enable_corruption = not play
    cfg.rewards["coffee_contact"] = RewardTermCfg(func=DoseCycle, weight=2.)
    cfg.actions["joint_pos"].scale = h2.ACTION_SCALE
    cfg.sim.nconmax, cfg.sim.njmax = 128, 512
    cfg.sim.mujoco.timestep = .002
    if pickup:
        cfg.sim.mujoco.timestep = .001
        cfg.sim.mujoco.cone = "elliptic"
        cfg.sim.mujoco.impratio = 100.
        cfg.sim.mujoco.iterations = 60
    cfg.decimation = round(1 / (cfg.sim.mujoco.timestep * FPS))
    if pickup:
        for sensor in cfg.scene.sensors:
            sensor.history_length = cfg.decimation
    cfg.episode_length_s = 26. if pickup else 16.
    cfg.viewer.body_name = "torso_link"
    cfg.viewer.distance, cfg.viewer.azimuth, cfg.viewer.elevation = 1.65, 305., -24.
    return cfg


def runner():
    # Same PPO architecture as the library's default; no G1 weights or model.
    cfg = g1_wbc_rl_cfg()
    cfg.experiment_name = "h2_coffee"
    cfg.actor.hidden_dims = cfg.critic.hidden_dims = (256, 128)
    return cfg


register_wbc_extension(
    WbcRobotSpec(robot_id=ROBOT_ID, project_root=PROJECT, make_env_cfg=make_env, make_rl_cfg=runner,
                 motion_spec=RobotMotionSpec(scene_cfg_fn=lambda: make_env().scene,
                                             foot_body_names=FEET, foot_sole_z=h2.FOOT_SOLE_Z, mjcf_path=ROBOT_XML)),
    WbcTaskConfig(task_id=TASK, robot_id=ROBOT_ID, experiment_name="h2_coffee",
                  description="H2 portafilter carry, press and return", build_env_cfg=make_env),
)


def pickup_env(*, play=False, task_id=PICK_TASK):
    return make_env(play=play, task_id=task_id)


register_wbc_extension(
    WbcRobotSpec(robot_id=PICK_ID, project_root=PROJECT, make_env_cfg=pickup_env, make_rl_cfg=runner,
                 motion_spec=RobotMotionSpec(scene_cfg_fn=lambda: pickup_env().scene,
                                             foot_body_names=FEET, foot_sole_z=h2.FOOT_SOLE_Z, mjcf_path=PICK_XML)),
    WbcTaskConfig(task_id=PICK_TASK, robot_id=PICK_ID, experiment_name="h2_pickup",
                  description="H2 grasp on mat, dose and return", build_env_cfg=pickup_env),
)
