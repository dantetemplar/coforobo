"""Teacher v5 free-cycle trainer, v2: learnable PPO, adaptive curriculum, honest evaluation.

Changes against cycle_train (v1, free-cycle-01), each tied to a measured failure:

* v1 trained the actor at lr 1e-6 under a 25x imitation term with sigma 0.01:
  PPO could not move the policy. v2: actor lr 3e-5..3e-4 adapted to a KL
  target, sigma 0.1-0.2, imitation weight annealed to zero (BC mode only),
  critic warm-up on a frozen BC actor.
* v1 spent ~40% of compute on 1800-decision parking trials that never
  survived. v2: 240-decision autonomous trials with early stop.
* v1 rewarded survival but almost not stage completion. v2 adds one-time
  milestone bonuses (latched per episode; states already reached at reset
  earn nothing) and a small time cost.
* v1 sampled the 14 reset strata uniformly. v2 samples them by a per-stratum
  success estimate (more weight on failing and borderline strata).
* v1 trained RL on one fixed tool layout. v2 randomizes portafilter and
  tamper XY/yaw on parking resets with a ramped amplitude.
* v1 BC targets were pre-IK nominal commands. v2 BC uses motor-aligned targets
  (cycle_labels.align) and input-noise augmentation, from every provided bank.

Evaluation is deterministic, from parking, with a fixed RNG stream for the
tool layout, identical between runs and checkpoints. Events in mid-cycle reset
windows are reported separately and never counted as autonomous completions.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import warp as wp

from coforobo.expert.cycle_bed import matrix
from coforobo.expert.cycle_env import SKILLS, Cycle
from coforobo.expert.cycle_train import Bank, Policy, imitation, load_bank
from coforobo.expert.v5_train import log_prob
from coforobo.policy.pickup_bc import park

TASK = 'h2-free-cycle-amo36-v2'
STRATA = ('from_park',)+SKILLS  # SKILLS already ends with the bank stratum 'park'
EVENTS = ('reach','touch','grip','picked','seated','filled','returned','bound','tamped','released')
# One-time milestone bonuses, in potential units (the full-cycle potential spans ~0..50).
BONUS = dict(reach=1.,touch=1.,grip=3.,picked=6.,seated=4.,filled=4.,returned=4.,bound=4.,tamped=4.,released=4.)
EVAL_SEED = 600613
# First failure cause per world (diagnostic only; termination rules are unchanged from v1).
CAUSES = ('alive','contact','grip_lost','fall','button','tool','material','other','solver')


@dataclass
class Config:
    bc: bool = True
    bc_updates: int = 3000
    bc_noise: float = .05           # input-noise augmentation in normalized units
    bc_weight: float = 1.           # imitation coefficient at the first actor update
    bc_anneal: int = 40             # updates until the imitation term reaches zero
    critic_warmup: int = 3          # updates with a frozen actor (BC mode only)
    lr_actor: float = 5e-5
    lr_critic: float = 3e-4
    lr_std: float = 3e-4
    log_std0: float = -3.5          # sigma 0.03 command units = 0.003 rad per decision (random walk)
    target_kl: float = .015
    gamma: float = .995
    lam: float = .95
    horizon: int = 60               # decisions per mixed-strata window (2 s)
    # Decisions per autonomous trial from parking. Must cover the evaluation horizon: v4 without
    # BC survived 99% of 8 s trials but hit the torso at ~10 s in all 2048 11 s evaluations
    # (integrated command bias after the trained horizon).
    trial: int = 330
    trial_every: int = 5
    time_cost: float = .01
    fail_cost: float = 8.
    tool_xy: float = .03            # max portafilter/tamper shift at full curriculum level
    tool_yaw: float = math.radians(12.)
    ramp: int = 30                  # updates to reach the full layout amplitude
    ramp_frac: float = 0.           # >0: amplitude grows 0 -> 1 over this fraction of the run time
    eval_steps: int = 330           # 11 s from parking (the demonstrator lifts at ~7-11 s)
    eval_xy: float = .02
    eval_yaw: float = math.radians(8.)
    eval_at: tuple = ()             # extra paired evaluations at these elapsed seconds
    frontier: int = 0               # 0: all bank strata from the start; k>0: unlock skills in cycle order,
                                    # starting with the first k, one more when the newest reaches promote
    promote: float = .5
    # Contact-budget curriculum (training only; evaluations and the audit stay strict).
    # A non-whitelisted contact costs contact_cost per decision-length (33 ms) of contact and
    # ends the episode once the episode's contact time exceeds the budget. The budget is
    # contact_budget ms until relax_until of the run time, then shrinks linearly to 0 at strict_at.
    contact_budget: float = 0.      # 0 = v1 rule (any contact is fatal)
    # Probe only. audit_every > 1 ends worlds by the Warp audit's rules (coforobo/audit/barista.py):
    # grip, seating and pressing are sampled every audit_every ms (20 = 50 Hz) and non-whitelisted
    # contacts are not fatal. The per-millisecond rules are still reported as strict_alive.
    audit_every: int = 1
    # Level hold: from this row (0 = off) until tracker_level_until, the basket servo also turns the
    # left wrist about the basket centre so the basket axis stays vertical (full basket, return, mat).
    tracker_level_from: int = 0
    tracker_stance_from: int = 0    # with tracker_stance: apply the torso attitude only from this row
    # Insertion clearance: carry the basket this much higher (m) while it slides over the fork rails
    # (ramp in from insert_from, out from insert_to to the landing), basket servo goal included.
    tracker_insert_lift: float = 0.
    tracker_insert_from: int = 270
    tracker_insert_to: int = 336
    tracker_level_until: int = 1712
    tracker_level_gain: float = .3
    distill_label: str = ''
    # Task tolerances (defaults = audit rules): basket tilt, chute alignment, return stillness, coffee loss.
    tol_level_deg: float = 3.
    tol_seat_m: float = .006
    tol_seat_z: float = 0.          # > 0: seat_m is the horizontal window and this the vertical one
    tol_support: float = .25        # fork support (N) needed to count as seated; < 0: not needed
    tol_quiet: float = .015
    tol_lost: float = .02
    contact_cost: float = 1.
    relax_until: float = .4
    strict_at: float = .85
    viable: float = .5              # drop bank strata whose hold-still survival (2 s) is below this
    # Finger channels (AMO 0:14) are integrated goal deltas: a 0.003 rad/decision random walk
    # opens a carried grip within 0.3 s. A dead zone makes small commands (noise, BC bias)
    # hold the fingers; deliberate motion passes with the zone subtracted. BC labels get the
    # inverse map, so the demonstrator's finger motion is reproduced exactly.
    hand_deadband: float = .08
    hand_label_tol: float = .02     # |label| below this is a hold (alignment noise), mapped to 0
    nominal_eval: bool = False      # also evaluate at the scene's own tool layout (no shift)
    # Closed-loop BC error is dominated by joint velocities (cycle_drift: 7.88 -> 0.68 mrad when
    # only velocities are replaced by the demonstration's). Extra input noise on every velocity
    # feature during cloning, in units of the feature's data std.
    bc_vel_noise: float = 0.
    bonus: dict | None = None       # per-event overrides of BONUS
    init: str = ''                  # continue from this checkpoint's policy (actor, critic, std, input stats)
    # Pre-grasp shaping. The demonstrator grips with the left hand mount 13.3 cm from the handle
    # centre (never closer), so v1's -12*|mount-handle| pulls the palm into the handle and the
    # 'reach' event (< 4 cm) can never fire. With a gain > 0 the pre-pick potential instead uses
    # the mean distance of the mount and thumb to their poses at the demonstrator's first grip,
    # expressed in the basket frame; 'reach' means within pregrasp_reach of that pose.
    pregrasp_gain: float = 0.
    pregrasp_reach: float = .02
    # Bodies whose demonstrator grip poses form the target. The hand alone lets the policy reach
    # by adducting the shoulder into the torso (v8 probe: left_shoulder_roll/torso in 1081/2048).
    pregrasp_bodies: tuple = ('left_hand_mount','left_hand_thumb_2_link')
    # Recovery starts: approach-stratum bank rows (no object contact yet) get Gaussian offsets on
    # the 14 arm joints and hold the perturbed pose, so the policy learns to return to the
    # demonstrator's funnel instead of only replaying it.
    approach_noise: float = 0.
    # Structured teacher: a frozen command-space field (cycle_field recipe, fitted here on the
    # first 8 s of every bank) drives the pickup; the PPO policy is a residual on top of it with
    # privileged observations. The field sees only its own command state since the reset and the
    # initial basket pose, and is switched off for good once the basket is field_lift above its
    # initial height (or at reset if the basket is already picked).
    field: bool = False
    field_lift: float = .115
    # Linearized cycle_retarget: the field acts in the nominal tool frame; the left wrist goal is
    # carried to the observed basket pose by a per-episode joint offset J+ [shift + w x (p*-a); w]
    # (J at the demonstrator's first grip), faded in with distance from parking and out with lift.
    retarget: bool = False
    # Scripted base (replaces the field): the demonstrator's own command trajectory (domain bank
    # motor_goal), time-indexed from the reset, tracked by a proportional command regulator and
    # retargeted per row to the episode's basket layout (left wrist Jacobian at every demonstrator
    # row, faded in off parking and out over the lift). Covers approach, grip, lift and carry;
    # the PPO policy is a zero-initialized residual on top.
    tracker: bool = False
    tracker_rows: int = 660
    tracker_retarget: bool = True
    # 'lift': the layout offset fades out while the basket is lifted (v13). 'carry': it is kept
    # through the lift (straight up out of the holder) and fades during the horizontal carry.
    tracker_fade: str = 'lift'
    # >0: the right hand and arm hold the demonstrator's goal of this row from then on (the left
    # arm keeps its seat support until tracker_rows; the right arm would otherwise reach for the
    # dose button, a later skill).
    tracker_freeze_right: int = 0
    # Exploration noise of the arm joints and the stance (action dims 14:36; log sigma; 0: log_std0).
    # sigma 0.01 there drops the tracker's seated rate from 40% to 12% (arms) and 6.5% (stance):
    # the grip is lost in the carry. Finger noise is absorbed by the dead zone.
    log_std_body: float = 0.
    log_std_min: float = -4.6
    # Colored exploration noise (Hollenstein et al. 2024, colored noise in PPO): per-world unit-variance
    # noise with power spectrum 1/f^beta along the rollout (0: white). The marginal stays N(mu, sigma).
    noise_beta: float = 0.
    # Retarget fade-in over the first rows instead of by arm distance from parking (0: distance).
    tracker_fadein_rows: int = 0
    # Object-centric servo (privileged basket pose): from this row on, the left arm goal integrates
    # gain * J+ [basket position and orientation error w.r.t. the demonstrator's basket trajectory,
    # moved by the same faded layout transform]. 0: off.
    tracker_servo_from: int = 0
    tracker_servo_gain: float = .3
    tracker_servo_rot: bool = True      # False: position only (the basket pivots in the compliant grip)
    tracker_servo_leak: float = 0.      # per-decision decay of the integrated correction (anti wind-up)
    tracker_servo_cap: float = 1.       # max joint-space norm of the integrated correction (rad)
    # Feedback share of the command regulator: b = g*(target_next-command)+(1-g)*(goal_next-goal_now).
    # g = 1 (pure P on the next goal) oscillates without damping under a one-decision action delay
    # (x' = x + r - x_prev: |z| = 1); g < 1 adds the reference feedforward and damps it.
    tracker_fb: float = 1.
    tracker_station: bool = False       # shift by the station offset (dose target vs the demo scene)
    probe_scene: int = 0                # probe only: build the env for this scene (reference stays domain)
    # Seat support (as the demonstrator's seat_support loop): while the demonstrator's basket rests on
    # the fork, move the left wrist down while the fork load is under lo N and up over hi N.
    tracker_seat: bool = False
    tracker_seat_step: float = .00005   # m per decision; acts only after the world's own landing
    tracker_seat_lo: float = 1.
    tracker_seat_hi: float = 4.
    # Grip loop: close the left fingers further (demo closing direction) while the weakest
    # handle-finger load is below tracker_grip_lo; relax slowly above tracker_grip_hi.
    tracker_grip: bool = False
    # Stance channels (AMO 28:36) reproduce the demonstrator's absolute torso attitude and pelvis height
    # (the bank has no stance labels; zeros keep the torso upright while the demonstrator leans up to 9 deg).
    tracker_stance: bool = False
    # Object-centric approach servo: drive the left wrist toward basket pose x demonstrator wrist-in-basket
    # pose from row tracker_approach_from until 5 rows before the grip; the correction then fades with the
    # layout weight. 0 = off.
    tracker_approach_from: int = 0
    tracker_approach_gain: float = .3
    tracker_stance_mask: tuple = (1.,1.,1.,1.)   # per-channel scale of roll, pitch, yaw, height
    tracker_limit_weight: float = 0.   # wpinv margin (rad); .2 avoids the left wrist pitch limit at the seat
    tracker_grip_lo: float = 1.5
    tracker_grip_hi: float = 4.
    tracker_grip_step: float = .003
    tracker_grip_max: float = .2
    # Higher finger-load floor around the landing on the fork (rows seat start -30 .. +60); 0 = off.
    tracker_grip_seat_lo: float = 0.
    tracker_right: bool = False         # right wrist retarget to the tamper's layout (knob, put back)
    # Servo target: 'demo' = the demonstrator's basket trajectory (CPU MuJoCo); 'nominal' = the basket
    # trajectory of this tracker's own clean nominal-layout rollout in the batched Warp env.
    tracker_servo_ref: str = 'demo'
    # With servo_ref 'nominal': load the domain's nominal basket trajectory from this file if it
    # exists (other scenes must use the domain's, not their own), else record and save it there.
    tracker_obj_file: str = ''
    tracker_servo_until: int = 0        # >0: no new correction from this row; it decays by servo_after
    tracker_servo_after: float = .05
    # Residual actions are scaled before they are added to the base (policy units keep sigma ~0.01):
    # arms and stance need ~20x smaller corrections than the fingers' dead-zone interface.
    residual_body_scale: float = 1.


def shape(a,width):
    """Dead zone on the 14 finger channels; arm and stance channels pass unchanged."""
    if width<=0:
        return a
    h = a[:,:14]
    return torch.cat((torch.sign(h)*(h.abs()-width).clamp_min(0.),a[:,14:]),1)


def unshape(y,width,tol):
    """Inverse of shape for supervised finger labels."""
    if width<=0:
        return y
    h = y[:,:14]
    h = torch.where(h.abs()>tol,h+width*torch.sign(h),0.)
    return torch.cat((h,y[:,14:]),1)


class FieldResidual(Policy):
    """Frozen command-space field + zero-initialized residual MLP (the PPO policy)."""

    def __init__(self,field,width,tol):
        super().__init__()
        self.field = field
        for q in field.parameters():
            q.requires_grad_(False)
        self.width,self.tol = width,tol

    def forward(self,x):
        from coforobo.expert.cycle_train import INPUT
        mu,value = super().forward(x[:,:INPUT])
        extra = x[:,INPUT:]
        f = torch.zeros_like(mu)
        f[:,:28] = self.field(extra[:,:28]*3,extra[:,28:32])
        return mu+unshape(f,self.width,self.tol)*extra[:,32:33],value


class FieldAudit(torch.nn.Module):
    """FieldResidual on raw audit observations: field state from the first observation."""

    def __init__(self,net,amo,lift,width,env=None):
        super().__init__()
        self.net,self.lift,self.width = net,lift,width
        self.register_buffer('amo',torch.as_tensor(amo))
        self.initial = None
        # Retarget constants and the nominal context come from the training env (domain scene).
        self.env = env if env is not None and getattr(env,'r',None) is not None else None

    def forward(self,x):
        from experiments.probes.cycle_field import scene
        prev,pose = x[:,156:201][:,self.amo.to(x.device)],x[:,201:208]
        e = self.env
        if self.initial is None:
            self.initial,self.context,self.z0 = prev.clone(),scene(pose),pose[:,2].clone()
            self.on = torch.ones(len(x),dtype=torch.bool,device=x.device)
            if e is not None:
                self.context = e.ref_context.expand(len(x),-1).clone()
                self.C = e.retarget_offset(pose)
                self.off = torch.zeros_like(self.C)
                self.home = prev[:,14:21].clone()
                self.lifted = torch.zeros(len(x),device=x.device)
        self.on &= pose[:,2]-self.z0<self.lift
        nominal = prev.clone()
        if e is not None:
            nominal[:,14:21] -= self.off
        mu,value = self.net(torch.cat((x,nominal-self.initial,self.context,self.on.float()[:,None]),1))
        if e is not None:
            mu = mu.clone()
            target = prev[:,14:21]-self.off+.1*mu[:,14:21].clamp(-1,1)
            w = smooth((target-self.home).norm(dim=1)/.6)
            self.lifted = torch.maximum(self.lifted,pose[:,2]-self.z0)
            off = (w*(1-smooth((self.lifted-.01)/.105)))[:,None]*self.C
            mu[:,14:21] += (off-self.off)*10
            self.off = off
        return shape(mu,self.width),value


class TrackerAudit(torch.nn.Module):
    """Residual policy + scripted tracker base on raw audit observations (parking start)."""

    def __init__(self,net,env,width):
        super().__init__()
        self.net,self.width = net,width
        self.ref,self.anchor,self.retarget = env.t_ref,env.t_anchor,env.t_retarget
        self.amo,self.cfg = env.amo,env.cfg
        self.k = None

    def forward(self,x):
        from coforobo.expert.v5 import OBS
        amo = self.amo.to(x.device)
        if self.k is None:
            self.k = torch.zeros(len(x),dtype=torch.long,device=x.device)
            self.layout = layout(x[:,201:208],self.anchor,self.retarget)
            if 'anchor_r' in self.ref:
                self.layout += layout(x[:,208:215],self.ref['anchor_r'],self.retarget)
            self.servo = torch.zeros(len(x),7,device=x.device)
            self.dz = torch.zeros(len(x),2,device=x.device)
            self.g = torch.zeros(len(x),device=x.device)
            self.scale = torch.ones(36,device=x.device)
            self.scale[14:] = self.cfg.residual_body_scale
        mu,value = self.net(x)
        # Scene features start at 215: fork, fork_b, dose target (221:224), mat, ...
        base = tracker_base(self.ref,self.k,x[:,156:201][:,amo[:28]],self.layout,self.anchor,self.cfg,
                            x[:,201:208],self.servo,x[:,221:224]-self.ref['chute0'],
                            x[:,OBS+25+3:OBS+25+5].sum(1),self.dz,x[:,OBS+25:OBS+25+3].amin(1),self.g)
        self.k = self.k+1
        return shape(mu*self.scale+base,self.width),value


# Best scripted privileged teacher found so far (pick, carry, seat; 20 s probes on 2048 worlds,
# domain scene, +-3 cm / +-12 deg basket layouts with physics randomization: picked .949, seated .841,
# alive .909; scene 17980031 with the approach servo from row 60: alive .843).
# The residual policy on top starts at zero. Use with Config(tracker=True, **TRACKER_TEACHER).
TRACKER_TEACHER = dict(tracker_rows=370,tracker_fb=.3,tracker_servo_from=145,tracker_servo_until=352,
                       tracker_servo_after=0.,tracker_servo_ref='nominal',tracker_servo_cap=.3,tracker_servo_gain=.6,
                       tracker_station=True,tracker_grip=True,tracker_grip_seat_lo=4.,tracker_limit_weight=.2,
                       tracker_approach_from=90,tracker_obj_file='/runs/tracker/nominal_370.pt')

# Full cycle (park -> pick -> seat -> button/dose -> return -> tamp -> park), 1790 decisions. Fast seat-hold
# loop, level hold after the dose, right-arm retarget, Warp-audit sampling of the task rules and relaxed
# tolerances (tilt 8 deg, chute 10 mm, return stillness .06, coffee loss 5 %). 2048 worlds, full layout and
# physics randomization: seated .916, full dose .335, return .328; returned worlds still fail in tamping.
# The 4 mm insertion clearance over the fork rails doubles the full dose within 20 s (.333 -> .709).
TRACKER_TEACHER_FULL = dict(TRACKER_TEACHER,tracker_rows=1793,eval_steps=1790,tracker_right=True,tracker_seat=True,
                            tracker_seat_step=.0003,tracker_seat_lo=1.5,tracker_seat_hi=6.,tracker_level_from=560,
                            tracker_insert_lift=.004,audit_every=20,tol_level_deg=8.,tol_seat_m=.01,tol_quiet=.06,
                            tol_lost=.05)


def wpinv(J,q,limits,margin=0.):
    """Right pseudo-inverse of a 6x7 arm Jacobian; with margin > 0, joints closer than margin (rad)
    to a command limit are weighted (margin/distance)^2 so the redundancy avoids them."""
    w = np.ones(J.shape[1])
    if margin>0:
        dist = np.minimum(q-limits[:,0],limits[:,1]-q)
        w = np.clip((margin/np.maximum(dist,1e-3))**2,1.,1e4)
    Wi = np.diag(1/w)
    return Wi@J.T@np.linalg.solve(J@Wi@J.T+1e-6*np.eye(len(J)),np.eye(len(J)))


def tracker_reference(model,data,amo,rows,fade='lift',freeze_right=0,fadein=0,limit_weight=0.):
    """Demonstrator command trajectory (bank rows) with per-row left wrist retarget constants."""
    import mujoco as mj
    amo = np.asarray(amo)
    rows = min(rows,len(data['motor_goal']))
    goal = np.asarray(data['motor_goal'][:rows])[:,amo[:28]].copy()
    if freeze_right>0:
        right = np.r_[7:14,21:28]
        goal[freeze_right:,right] = goal[freeze_right-1,right]
    qpos = np.asarray(data['qpos'][:rows])
    d = mj.MjData(model)
    body = model.body('left_wrist_yaw_link').id
    dofs = model.jnt_dofadr[model.actuator_trnid[amo[14:21],0]]
    jp,jr = np.empty((3,model.nv)),np.empty((3,model.nv))
    pinv,wrist = np.empty((rows,7,6)),np.empty((rows,3))
    body_r = model.body('right_wrist_yaw_link').id
    dofs_r = model.jnt_dofadr[model.actuator_trnid[amo[21:28],0]]
    pinv_r,wrist_r = np.empty((rows,7,6)),np.empty((rows,3))
    # Demonstrator's left wrist in the basket frame (object-centric approach servo).
    rel_p,rel_R = np.empty((rows,3)),np.empty((rows,3,3))
    bq = qpos[:,-14:-7]
    for k in range(rows):
        d.qpos[:] = qpos[k]
        mj.mj_kinematics(model,d)
        mj.mj_comPos(model,d)
        mj.mj_jacBody(model,d,jp,jr,body)
        J = np.r_[jp,jr][:,dofs]
        pinv[k] = wpinv(J,goal[k,14:21],model.actuator_ctrlrange[amo[14:21]],limit_weight)
        wrist[k] = d.xpos[body]
        Rb = np.empty(9)
        mj.mju_quat2Mat(Rb,bq[k,3:7])
        Rb = Rb.reshape(3,3)
        rel_p[k] = Rb.T@(d.xpos[body]-bq[k,:3])
        rel_R[k] = Rb.T@d.xmat[body].reshape(3,3)
        mj.mj_jacBody(model,d,jp,jr,body_r)
        J = np.r_[jp,jr][:,dofs_r]
        pinv_r[k] = wpinv(J,goal[k,21:28],model.actuator_ctrlrange[amo[21:28]],limit_weight)
        wrist_r[k] = d.xpos[body_r]
    lifted = np.maximum.accumulate(qpos[:,-12]-qpos[0,-12])
    reach = np.linalg.norm(goal[:,14:21]-goal[:1,14:21],axis=1)
    def s(t):
        t = np.clip(t,0,1)
        return t*t*(3-2*t)
    rise = s(np.arange(rows)/fadein) if fadein>0 else s(reach/.6)
    if fade=='lift':
        weight = rise*(1-s((lifted-.01)/.105))
    else:
        support = np.asarray(data['loads'][:,3:5]).sum(1)
        k0 = int(np.argmax(lifted>=.105))+15
        k1 = int(np.argmax(support>.25))-60
        weight = rise*(1-s((np.arange(rows)-k0)/max(1,k1-k0)))
    # Right arm: the tamper's layout. Faded in on the approach to its knob, out while it works on the
    # basket (fixed station place), in again to put it back on its own (randomized) spot.
    loads = np.asarray(data['loads'][:rows])
    knob = np.flatnonzero(loads[:,9:13].sum(1)>.5)
    weight_r = np.zeros(rows)
    if len(knob):
        tz = qpos[:,-5]-qpos[0,-5]
        ty = np.abs(qpos[:,-6]-qpos[0,-6])
        k_on,k_off = int(knob[0]),int(knob[-1])
        k_lift = k_on+int(np.argmax(tz[k_on:]>.05))
        k_away = k_lift+int(np.argmax(ty[k_lift:]>.1))
        k_back = k_away+int(np.argmax(ty[k_away:]<.1))
        r = np.arange(rows)
        weight_r = (s((r-(k_on-170))/170)*(1-s((r-k_lift)/max(1,k_away-k_lift)))
                    +s((r-(k_back-30))/30)*(1-s((r-(k_off+30))/30)))
        weight_r = np.clip(weight_r,0,1)
    # Station frame: the left arm after the grip (carry, seat, return to the mat), the right arm
    # whenever it is not tamper-relative (button, tamping into the basket on the station mat).
    grip_row = int(np.argmax(loads[:,:3].min(1)>.5))
    rest = np.flatnonzero(loads[:,3:5].sum(1)>.25)
    seat = np.zeros(rows)
    if len(rest):
        seat[rest[0]:rest[-1]+1] = 1.
    ws = np.where(np.arange(rows)>=grip_row,1-weight,0.)
    ws_r = 1-weight_r
    close = goal[grip_row,:7]-goal[max(0,grip_row-40),:7]
    close = close/max(np.linalg.norm(close),1e-6)
    hold = loads[:,:3].min(1)>.5
    held = np.zeros(rows)
    if hold.any():
        last = int(np.flatnonzero(hold)[-1])
        held[grip_row+10:last-10] = 1.
    landing = np.zeros(rows)
    if len(rest):
        landing[max(0,rest[0]-30):rest[0]+60] = 1.
    # Torso attitude = pelvis attitude + waist joints; standing() takes it as absolute targets
    # (.15 rad per unit roll, .25 rad per unit pitch and yaw) and the pelvis height at .025 m per unit.
    quat = qpos[:,3:7]
    w_,x_,y_,z_ = quat.T
    roll = np.arctan2(2*(w_*x_+y_*z_),1-2*(x_*x_+y_*y_))
    pitch = np.arcsin(np.clip(2*(w_*y_-z_*x_),-1,1))
    yaw = np.arctan2(2*(w_*z_+x_*y_),1-2*(y_*y_+z_*z_))
    waist = qpos[:,[model.jnt_qposadr[model.joint(n).id] for n in ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')]]
    stance = np.zeros((rows,8))
    stance[:,0] = (roll+waist[:,1])/.15
    stance[:,1] = (pitch+waist[:,2])/.25
    stance[:,2] = (yaw+waist[:,0])/.25
    stance[:,3] = (qpos[:,2]-1.04252)/.025
    # Zero stance commands already reproduce the demonstrator's posture up to the seat (absolute
    # targets double the lean: the thumb hits the mat at the grasp); command only the change
    # relative to the pick-and-carry posture (median over rows before the seat).
    first = int(rest[0]) if len(rest) else rows
    stance[:,:3] -= np.median(stance[:max(1,first),:3],axis=0)
    stance[:,3] = 0.
    stance = np.clip(stance,-1,1)
    d.qpos[:] = qpos[0]
    mj.mj_kinematics(model,d)
    site = model.site('dose_target')
    chute0 = d.site_xpos[site.id].copy()
    return dict(goal=goal,pinv=pinv,wrist=wrist,weight=weight,anchor=qpos[0,-14:-7].copy(),
                obj=qpos[:,-14:-7].copy(),tick=np.asarray(data['tick'][:rows]),
                pinv_r=pinv_r,wrist_r=wrist_r,weight_r=weight_r,anchor_r=qpos[0,-7:].copy(),
                ws=ws,ws_r=ws_r,chute0=chute0,seat=seat,close=close,held=held,stance=stance,landing=landing,
                rel_p=rel_p,rel_R=rel_R,grip_row=np.full(1,grip_row))


def layout(pose,anchor,retarget):
    """Basket shift and rotation of each world relative to the demonstrator's (n,7) -> (n,3),(n,3,3)."""
    R = matrix(pose[:,3:7].double()).float()@matrix(anchor[None,3:7].double()).float().transpose(1,2)
    shift = pose[:,:3]-anchor[:3]
    if not retarget:
        R = torch.eye(3,device=pose.device).expand(len(pose),3,3).clone()
        shift = torch.zeros_like(shift)
    return shift,R


def expmap(v):
    """Rotation matrices of a batch of rotation vectors (Rodrigues)."""
    a = v.norm(dim=1).clamp_min(1e-9)
    k = v/a[:,None]
    K = torch.zeros(len(v),3,3,device=v.device)
    K[:,0,1],K[:,0,2],K[:,1,0],K[:,1,2],K[:,2,0],K[:,2,1] = -k[:,2],k[:,1],k[:,2],-k[:,0],-k[:,1],k[:,0]
    I = torch.eye(3,device=v.device).expand(len(v),3,3)
    return I+torch.sin(a)[:,None,None]*K+(1-torch.cos(a))[:,None,None]*(K@K)


def foreign_pairs(env,mask,top=8):
    """Most frequent non-whitelisted contact body pairs in the masked worlds (probe diagnostics)."""
    from collections import Counter
    d = env.w.sim.wp_data
    c = d.contact
    n = int(wp.to_torch(d.nacon)[0])
    g = wp.to_torch(c.geom)[:n].long()
    w = wp.to_torch(c.worldid)[:n].long()
    lk = wp.to_torch(env.contacts.lookup)
    ok = (g.min(1).values>=0)&(w>=0)
    g,w = g[ok],w[ok]
    sel = (lk[g[:,0],g[:,1]]==20)&mask[w]
    m = env.m
    names = Counter()
    for a,b in g[sel].cpu().numpy().tolist():
        x = m.body(int(m.geom_bodyid[a])).name+':'+m.geom(a).name
        y = m.body(int(m.geom_bodyid[b])).name+':'+m.geom(b).name
        names[' | '.join(sorted((x,y)))] += 1
    return names.most_common(top)


def tracker_base(ref,k,command,lay,anchor,cfg,pose=None,servo=None,station=None,support=None,dz=None,
                 grip=None,g=None,wpose=None,aps=None):
    """Proportional command regulator toward the (retargeted) demonstrator goal of the next row.

    With pose and servo (n,7) state: closed-loop correction of the left arm toward the
    demonstrator's basket trajectory (faded layout transform), integrated in servo.
    """
    K = len(ref['goal'])
    now = k.clamp_max(K-1)          # the observed state is row k of the reference
    k = (k+1).clamp_max(K-1)
    target = ref['goal'][k].clone()
    shift,R = lay[0],lay[1]
    lever = ref['wrist'][k]-anchor[:3]
    twist = torch.cat((shift+torch.einsum('nij,nj->ni',R,lever)-lever,rotvec(R)),1)
    w = ref['weight'][k][:,None]
    target[:,14:21] += w*torch.einsum('nij,nj->ni',ref['pinv'][k],twist)
    ins = None
    if cfg.tracker_insert_lift>0:
        r = now.float()
        ins = cfg.tracker_insert_lift*smooth((r-cfg.tracker_insert_from)/20)*(1-smooth((r-cfg.tracker_insert_to)/18))
        up = torch.zeros(len(k),6,device=target.device)
        up[:,2] = ins
        target[:,14:21] += torch.einsum('nij,nj->ni',ref['pinv'][k],up)
    if cfg.tracker_seat and dz is not None and support is not None:
        # dz[:,0] wrist height offset, dz[:,1] latched landing (fork support seen in the seat window).
        on = ref['seat'][now]>0
        dz[:,1] = torch.where(on,torch.maximum(dz[:,1],(support>.25).float()),0.)
        on = on&(dz[:,1]>0)
        step = torch.where(support<cfg.tracker_seat_lo,-cfg.tracker_seat_step,
                           torch.where(support>cfg.tracker_seat_hi,cfg.tracker_seat_step,0.))
        dz[:,0] = torch.where(on,(dz[:,0]+step).clamp(-.01,.004),dz[:,0]*.95)
        down = torch.zeros(len(k),6,device=dz.device)
        down[:,2] = dz[:,0]
        target[:,14:21] += torch.einsum('nij,nj->ni',ref['pinv'][k],down)
    if cfg.tracker_approach_from>0 and wpose is not None and aps is not None and pose is not None:
        Rb = matrix(pose[:,3:7].double()).float()
        goal_p = pose[:,:3]+torch.einsum('nij,nj->ni',Rb,ref['rel_p'][now])
        goal_R = Rb@ref['rel_R'][now]
        e_pos = goal_p-wpose[0]
        e_rot = rotvec(goal_R@wpose[1].transpose(1,2))
        dq = cfg.tracker_approach_gain*torch.einsum('nij,nj->ni',ref['pinv'][now],torch.cat((e_pos,e_rot),1))
        dq = dq*(.01/dq.norm(dim=1,keepdim=True).clamp_min(.01))
        active = ((now>=cfg.tracker_approach_from)&(now<ref['grip_row'][0].long()-5))[:,None]
        nxt = aps+dq
        nxt = nxt*(.3/nxt.norm(dim=1,keepdim=True).clamp_min(.3))
        aps.copy_(torch.where(active,nxt,aps))
        fade = torch.where(now<ref['grip_row'][0].long(),1.,ref['weight'][k])
        target[:,14:21] += fade[:,None]*aps
        ref['_aerr'] = (e_pos.norm(dim=1),e_rot.norm(dim=1))
    if cfg.tracker_grip and g is not None and grip is not None:
        on = ref['held'][now]>0
        lo = cfg.tracker_grip_lo
        if cfg.tracker_grip_seat_lo>0:
            lo = torch.where(ref['landing'][now]>0,cfg.tracker_grip_seat_lo,cfg.tracker_grip_lo)
        step = torch.where(grip<lo,cfg.tracker_grip_step,
                           torch.where(grip>cfg.tracker_grip_hi,-.25*cfg.tracker_grip_step,0.))
        g.copy_(torch.where(on,(g+step).clamp(0,cfg.tracker_grip_max),g*.9))
        target[:,:7] += g[:,None]*ref['close']
    if cfg.tracker_station and station is not None:
        twist = torch.cat((station,torch.zeros_like(station)),1)
        target[:,14:21] += ref['ws'][k][:,None]*torch.einsum('nij,nj->ni',ref['pinv'][k],twist)
        target[:,21:28] += ref['ws_r'][k][:,None]*torch.einsum('nij,nj->ni',ref['pinv_r'][k],twist)
    if len(lay)>2 and 'anchor_r' in ref:
        shift_r,R_r = lay[2],lay[3]
        a_r = ref['anchor_r']
        lever = ref['wrist_r'][k]-a_r[:3]
        twist = torch.cat((shift_r+torch.einsum('nij,nj->ni',R_r,lever)-lever,rotvec(R_r)),1)
        target[:,21:28] += ref['weight_r'][k][:,None]*torch.einsum('nij,nj->ni',ref['pinv_r'][k],twist)
    if servo is not None and cfg.tracker_servo_from>0:
        # Compare with the reference basket of the same row: the next row's would be a constant lead
        # during motion, integrated as an error (servo wind-up).
        obj = ref['obj'][now]
        w = ref['weight'][now][:,None]
        Rw = expmap(w*rotvec(R))
        goal_p = obj[:,:3]+w*(shift+torch.einsum('nij,nj->ni',R,obj[:,:3]-anchor[:3])-(obj[:,:3]-anchor[:3]))
        if cfg.tracker_station and station is not None:
            goal_p = goal_p+ref['ws'][now][:,None]*station
        if ins is not None:
            goal_p = goal_p+torch.stack((torch.zeros_like(ins),torch.zeros_like(ins),ins),1)
        goal_R = Rw@matrix(obj[:,3:7].double()).float()
        cur_R = matrix(pose[:,3:7].double()).float()
        e_rot = rotvec(goal_R@cur_R.transpose(1,2))
        e_pos = goal_p-pose[:,:3]
        arm = ref['wrist'][now]-obj[:,:3]
        if not cfg.tracker_servo_rot:
            e_rot = torch.zeros_like(e_rot)
        v = e_pos+torch.cross(e_rot,arm,dim=1)
        dq = cfg.tracker_servo_gain*torch.einsum('nij,nj->ni',ref['pinv'][now],torch.cat((v,e_rot),1))
        dq = dq*(.01/dq.norm(dim=1,keepdim=True).clamp_min(.01))
        on = (k>=cfg.tracker_servo_from)[:,None]
        if cfg.tracker_servo_until>0:
            late = (k>=cfg.tracker_servo_until)[:,None]
            dq = torch.where(late,0.,dq)
            leak = torch.where(late,cfg.tracker_servo_after,cfg.tracker_servo_leak)
        else:
            leak = cfg.tracker_servo_leak
        nxt = servo*(1-leak)+dq
        if cfg.tracker_level_from>0:
            zb = cur_R[:,:,2]
            e_lv = torch.cross(zb,zb.new_tensor([0.,0.,1.]).expand_as(zb),dim=1)
            arm_w = wpose[0]-pose[:,:3] if wpose is not None else arm
            dq_l = cfg.tracker_level_gain*torch.einsum('nij,nj->ni',ref['pinv'][now],
                                                         torch.cat((torch.cross(e_lv,arm_w,dim=1),e_lv),1))
            dq_l = dq_l*(.005/dq_l.norm(dim=1,keepdim=True).clamp_min(.005))
            act = ((now>=cfg.tracker_level_from)&(now<cfg.tracker_level_until))[:,None]
            nxt = nxt+torch.where(act,dq_l,0.)
        nxt = nxt*(cfg.tracker_servo_cap/nxt.norm(dim=1,keepdim=True).clamp_min(cfg.tracker_servo_cap))
        servo.copy_(torch.where(on,nxt,0.))
        ref['_err'] = (e_pos.norm(dim=1),e_rot.norm(dim=1),servo.norm(dim=1))
        target[:,14:21] += servo
    b = torch.zeros(len(k),36,device=command.device)
    e = target-command
    if cfg.tracker_fb<1:
        ff = ref['goal'][k]-ref['goal'][(k-1).clamp_min(0)]
        e = cfg.tracker_fb*e+(1-cfg.tracker_fb)*ff
    b[:,:28] = (e/.1).clamp(-1,1)
    if cfg.tracker_stance:
        b[:,28:36] = ref['stance'][k]
        b[:,28:32] = b[:,28:32]*b.new_tensor(cfg.tracker_stance_mask)
        if cfg.tracker_stance_from>0:
            b[:,28:36] = torch.where((now>=cfg.tracker_stance_from)[:,None],b[:,28:36],0.)
    # The env's finger dead zone is part of the interface: pre-compensate it.
    return unshape(b,cfg.hand_deadband,cfg.hand_label_tol)


class Shaped(torch.nn.Module):
    """Deterministic policy with the training action interface, for the held-out audit."""

    def __init__(self,net,width):
        super().__init__()
        self.net,self.width = net,width

    def forward(self,x):
        mu,value = self.net(x)
        return shape(mu,self.width),value


def rotvec(R):
    """Rotation vectors of a batch of rotation matrices."""
    v = torch.stack((R[:,2,1]-R[:,1,2],R[:,0,2]-R[:,2,0],R[:,1,0]-R[:,0,1]),1)/2
    angle = torch.acos(((R[:,0,0]+R[:,1,1]+R[:,2,2]-1)/2).clamp(-1,1))
    return v*torch.where(angle>1e-6,angle/torch.sin(angle).clamp_min(1e-9),1.)[:,None]


def smooth(t):
    t = t.clamp(0,1)
    return t*t*(3-2*t)


def retarget_constants(model,qpos,amo):
    """Pseudo-inverse of the left wrist Jacobian (7 arm joints) at a demonstrator grip state."""
    import mujoco as mj
    d = mj.MjData(model)
    d.qpos[:] = qpos
    mj.mj_kinematics(model,d)
    mj.mj_comPos(model,d)
    body = model.body('left_wrist_yaw_link').id
    jp,jr = np.empty((3,model.nv)),np.empty((3,model.nv))
    mj.mj_jacBody(model,d,jp,jr,body)
    dofs = model.jnt_dofadr[model.actuator_trnid[np.asarray(amo)[14:21],0]]
    J = np.r_[jp,jr][:,dofs]
    pinv = J.T@np.linalg.solve(J@J.T+1e-6*np.eye(6),np.eye(6))
    return dict(pinv=pinv,wrist=d.xpos[body].copy(),anchor=model.qpos0[-14:-7].copy())


def quat_mul(a,b):
    aw,ax,ay,az = a.unbind(-1)
    bw,bx,by,bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw),-1)


class Cycle2(Cycle):
    """Mixed parking/bank resets, tool layout randomization and milestone bonuses."""

    def __init__(self,n,seed,cfg: Config):
        # Allocated before the parent captures the CUDA graph of _tick.
        self.broken = torch.zeros(n,dtype=torch.bool,device='cuda:0')
        self.cause = torch.zeros(n,dtype=torch.long,device='cuda:0')
        self.capacity = torch.zeros((),dtype=torch.bool,device='cuda:0')
        self.contact_ms = torch.zeros(n,device='cuda:0')
        self.budget = torch.zeros((),device='cuda:0')
        self.tol = dict(level_deg=cfg.tol_level_deg,seat_m=cfg.tol_seat_m,seat_z=cfg.tol_seat_z,support=cfg.tol_support,
                        quiet=cfg.tol_quiet,lost=cfg.tol_lost)
        super().__init__(n,seed)
        # Contacts are judged by the budget below (budget 0 reproduces the v1 rule exactly).
        self.fatal.fill_(False)
        self.cfg = cfg
        m = self.m
        q = park(m)
        q[m.joint('head_pitch_joint').qposadr.item()] = .82
        self.park_q = self.w.qpos.new_tensor(q)
        self.latched = torch.zeros(n,len(EVENTS),dtype=torch.bool,device=self.dev)
        self.bonus = self.w.qpos.new_tensor([{**BONUS,**(cfg.bonus or {})}[k] for k in EVENTS])
        self.cap_geom = m.geom('cap').id
        self.grasp_bodies = torch.as_tensor([m.body(b).id for b in cfg.pregrasp_bodies],device=self.dev)
        self.grasp_offset = None

    def set_field_reference(self,goal0,pose0):
        """Demonstrator tick-0 command and basket pose: the field's origin for bank-row resets."""
        from experiments.probes.cycle_field import scene
        self.ref_goal = goal0.to(self.dev,torch.float32)
        self.ref_context = scene(pose0.to(self.dev,torch.float32)[None])[0]
        self.ref_z = float(pose0[2])
        n = self.n
        self.f_initial = torch.zeros(n,28,device=self.dev)
        self.f_context = torch.zeros(n,4,device=self.dev)
        self.f_z0 = torch.zeros(n,device=self.dev)
        self.f_on = torch.zeros(n,dtype=torch.bool,device=self.dev)
        self.r_C = torch.zeros(n,7,device=self.dev)
        self.r_off = torch.zeros(n,7,device=self.dev)
        self.r_home = torch.zeros(n,7,device=self.dev)
        self.r_lift = torch.zeros(n,device=self.dev)
        self.r = None

    def set_tracker(self,ref,retarget=True):
        f = {k:torch.as_tensor(v,device=self.dev,dtype=torch.float32) for k,v in ref.items() if k!='tick'}
        self.t_anchor = f.pop('anchor')
        if not self.cfg.tracker_right:
            f.pop('anchor_r',None)
        self.t_ref = f
        self.t_tick = torch.as_tensor(ref['tick'],device=self.dev,dtype=torch.float64)
        self.t_retarget = retarget
        self.t_k = torch.zeros(self.n,dtype=torch.long,device=self.dev)
        self.t_servo = torch.zeros(self.n,7,device=self.dev)
        self.t_dz = torch.zeros(self.n,2,device=self.dev)
        self.t_g = torch.zeros(self.n,device=self.dev)
        self.t_aps = torch.zeros(self.n,7,device=self.dev)
        self.t_wrist_id = self.m.body('left_wrist_yaw_link').id
        self.t_layout = layout(self.w.qpos[:,-14:-7],self.t_anchor,False)
        self.t_scale = torch.ones(36,device=self.dev)
        self.t_scale[14:] = self.cfg.residual_body_scale

    @torch.no_grad()
    def record_nominal(self,starts):
        """Basket trajectory of a clean nominal-layout tracker rollout from parking (servo off)."""
        cfg = self.cfg
        K = len(self.t_ref['goal'])
        path = Path(cfg.tracker_obj_file) if cfg.tracker_obj_file else None
        if path is not None and path.exists():
            obj = torch.load(path,map_location=self.dev)
            if len(obj)<K:
                # The servo reads the nominal only inside its window; later rows are never used.
                if not 0<cfg.tracker_servo_until<len(obj):
                    raise ValueError('Nominal basket trajectory is shorter than the reference')
                obj = torch.cat((obj,obj[-1:].expand(K-len(obj),-1)))
            self.t_ref['obj'] = obj[:K].to(self.dev)
            return -1
        servo,self.cfg = cfg.tracker_servo_from,replace(cfg,tracker_servo_from=0)
        c = np.zeros(len(STRATA),dtype=int)
        c[0] = self.n
        s,strata = starts.sample(c)
        self.reset_mixed(s,strata==0,0.,0.)
        K = len(self.t_ref['goal'])
        obj = [self.w.qpos[:,-14:-7].clone()]
        for _ in range(K-1):
            self.step2(torch.zeros(self.n,36,device=self.dev))
            obj.append(self.w.qpos[:,-14:-7].clone())
        obj = torch.stack(obj,1)
        ok = ~self.bad
        self.cfg = cfg
        if ok.sum()<self.n//2:
            raise RuntimeError('Nominal tracker rollout failed')
        self.t_ref['obj'] = obj[ok.nonzero()[0,0]]
        if path is not None:
            if cfg.probe_scene:
                raise ValueError('The nominal basket trajectory is recorded in the domain scene only')
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(self.t_ref['obj'].cpu(),path)
        return int(ok.sum())

    def tracker_reset(self,park_mask,tick):
        # Bank rows continue the demonstrator's clock at their own tick; parking starts at row 0.
        k = torch.searchsorted(self.t_tick,tick.double().contiguous()).clamp_max(len(self.t_tick)-1)
        self.t_k.copy_(torch.where(park_mask,0,k))
        self.t_servo.zero_()
        self.t_dz.zero_()
        self.t_g.zero_()
        self.t_aps.zero_()
        shift,R = layout(self.w.qpos[:,-14:-7],self.t_anchor,self.t_retarget)
        pm = park_mask[:,None]
        eye = torch.eye(3,device=self.dev)
        self.t_layout = (torch.where(pm,shift,0.),torch.where(pm[:,:,None],R,eye))
        if 'anchor_r' in self.t_ref:
            shift_r,R_r = layout(self.w.qpos[:,-7:],self.t_ref['anchor_r'],self.t_retarget)
            self.t_layout += (torch.where(pm,shift_r,0.),torch.where(pm[:,:,None],R_r,eye))

    def tracker_action(self):
        station = (self.station.xyz[2]-self.t_ref['chute0']).expand(self.n,-1)
        return tracker_base(self.t_ref,self.t_k,self.prev[:,self.amo[:28]],self.t_layout,self.t_anchor,self.cfg,
                            self.w.qpos[:,-14:-7],self.t_servo,station,self.contacts.loads[:,3:5].sum(1),self.t_dz,
                            self.contacts.loads[:,:3].amin(1),self.t_g,
                            (self.xyz[:,self.t_wrist_id],matrix(self.quat[:,self.t_wrist_id].double()).float()),self.t_aps)

    def set_retarget(self,constants):
        c = constants
        self.r = dict(pinv=torch.as_tensor(c['pinv'],device=self.dev,dtype=torch.float32),
                      wrist=torch.as_tensor(c['wrist'],device=self.dev,dtype=torch.float32),
                      anchor=torch.as_tensor(c['anchor'],device=self.dev,dtype=torch.float32))

    def retarget_offset(self,pose):
        """Per-world joint offset C for basket poses (n,7) relative to the nominal anchor."""
        a = self.r['anchor']
        R = matrix(pose[:,3:7].double()).float()@matrix(a[None,3:7].double()).float().transpose(1,2)
        w = rotvec(R)
        lever = self.r['wrist']-a[:3]
        dx = pose[:,:3]-a[:3]+torch.einsum('nij,j->ni',R,lever)-lever
        return torch.cat((dx,w),1)@self.r['pinv'].T

    def field_reset(self,park_mask):
        from experiments.probes.cycle_field import scene
        pm = park_mask[:,None]
        self.f_initial.copy_(torch.where(pm,self.prev[:,self.amo],self.ref_goal))
        self.f_context.copy_(torch.where(pm,scene(self.w.qpos[:,-14:-7]),self.ref_context))
        self.f_z0.copy_(torch.where(park_mask,self.w.qpos[:,-12],self.ref_z))
        self.f_on.copy_((self.status[:,0]==0)&(self.w.qpos[:,-12]-self.f_z0<self.cfg.field_lift))
        if self.r is not None:
            # The field acts in the nominal frame (its own training context).
            self.f_context.copy_(self.ref_context.expand(self.n,-1))
            self.r_C.copy_(torch.where(pm,self.retarget_offset(self.w.qpos[:,-14:-7]),0.))
            self.r_off.zero_()
            self.r_home.copy_(self.prev[:,self.amo[14:21]])
            self.r_lift.zero_()

    def nominal_goal(self):
        g = self.prev[:,self.amo].clone()
        if self.r is not None:
            g[:,14:21] -= self.r_off
        return g

    def retarget_action(self,a):
        """Nominal-frame command -> real command, updating the episode's joint offset."""
        a = a.clone()
        arm = self.amo[14:21]
        nominal = self.prev[:,arm]-self.r_off+.1*a[:,14:21].clamp(-1,1)
        w = smooth((nominal-self.r_home).norm(dim=1)/.6)
        self.r_lift = torch.maximum(self.r_lift,self.w.qpos[:,-12]-self.f_z0)
        w = w*(1-smooth((self.r_lift-.01)/.105))
        off = w[:,None]*self.r_C
        a[:,14:21] += (off-self.r_off)*10
        self.r_off = off
        return a

    def observe(self):
        x = super().observe()
        if getattr(self,'f_on',None) is None:
            return x
        self.f_on &= self.w.qpos[:,-12]-self.f_z0<self.cfg.field_lift
        return torch.cat((x,self.nominal_goal()-self.f_initial,self.f_context,self.f_on.float()[:,None]),1)

    def set_grasp(self,bank):
        """Mount and thumb poses at the demonstrator's first grip rows, in the basket frame."""
        grip = torch.nonzero(bank.data['loads'][:,:3].amin(1)>.5).flatten()[:10]
        ids = grip[torch.arange(self.n,device=self.dev)%len(grip)]
        s = {k:v[ids] for k,v in bank.data.items()}
        self.reset_mixed(s,torch.zeros(self.n,dtype=torch.bool,device=self.dev),0.,0.)
        R = matrix(self.quat[:,self.basket].double()).float()
        rel = self.xyz[:,self.grasp_bodies]-self.xyz[:,self.basket][:,None]
        self.grasp_offset = torch.einsum('nji,nkj->nki',R,rel).mean(0)
        return self.grasp_offset.tolist()

    def pregrasp(self):
        R = matrix(self.quat[:,self.basket].double()).float()
        target = self.xyz[:,self.basket][:,None]+torch.einsum('nij,kj->nki',R,self.grasp_offset)
        return (self.xyz[:,self.grasp_bodies]-target).norm(dim=2).mean(1)

    def progress(self):
        p = super().progress()
        if getattr(self,'grasp_offset',None) is None or self.cfg.pregrasp_gain<=0:
            return p
        old = (self.xyz[:,self.left]-self.geom[:,self.handle]).norm(dim=1)
        shaped = p+12*old-self.cfg.pregrasp_gain*self.pregrasp()
        return torch.where(self.status[:,0]>0,p,shaped)

    def _tick(self):
        super()._tick()
        w = self.w
        d = w.sim.wp_data
        # A world whose constraint rows overflow or whose state is nonfinite is a
        # physical failure of that world (terminated, never a training sample).
        # mujoco-warp 4.1 keeps an overflow bitmask per world (narrowphase, CCD, EPA, bad qacc, ...).
        self.broken.logical_or_(~torch.isfinite(w.qpos).all(1)|~torch.isfinite(w.qvel).all(1)|(w.nefc>d.njmax)
                                |(w.overflow!=0))
        # Only the shared contact count cannot be attributed to one world.
        self.capacity.logical_or_(w.nacon[0]>d.naconmax)
        loads = self.contacts.loads
        self.contact_ms.add_(((loads[:,20]>0)&~self.bad).float())
        over = self.contact_ms>self.budget
        self.strict_bad.logical_or_(self.contact_ms>0)
        self.bad.logical_or_(over)
        flags = torch.stack((over,(self.status[:,0]>0)&(loads[:,:3].amin(1)<=.5),w.qpos[:,2]<.88,
                             (loads[:,5]>.2)|(w.qpos[:,self.station.travel]>.008),
                             (loads[:,7]>0)|(loads[:,9:12].sum(1)>.5)|(self.peak>=115.),self.bed.bad),1)
        code = torch.where(flags.any(1),flags.float().argmax(1)+1,7)
        code = torch.where(self.broken,8,code)
        self.cause.copy_(torch.where((self.cause==0)&(self.bad|self.broken),code,self.cause))

    def check(self):
        if self.bed.invalid.any().item():
            raise FloatingPointError('Training material mass or range invariant failed')
        if self.capacity.item():
            raise RuntimeError('Shared Warp contact capacity or solver overflow')

    def parking_state(self):
        """The demonstrator's tick-0 state: parked robot, tools at rest, empty basket."""
        n,w,b = self.n,self.w,self.bed
        w.sim.reset()
        w.qpos.copy_(self.park_q.expand(n,-1))
        w.qvel.zero_()
        w.sim.forward()
        basket = w.qpos[:,-14:-7]
        def z(*shape,dtype=torch.float32):
            return torch.zeros(n,*shape,device=self.dev,dtype=dtype)
        return dict(qpos=w.qpos.clone(),qvel=z(w.qvel.shape[1]),warm=z(self.warm.shape[1]),
                    ctrl=self.home.expand(n,-1).clone(),prev=self.home.expand(n,-1).clone(),
                    status=z(6),touch=z(66),loads=z(20),coffee=z(25),
                    h=torch.zeros_like(b.h),depth=torch.zeros_like(b.depth),lost=torch.zeros_like(b.lost),
                    vel=torch.zeros_like(b.vel),omega=torch.zeros_like(b.omega),
                    last=basket[:,:3].double(),rotation=matrix(basket[:,3:7].double()),
                    packets=z(64,7,dtype=torch.float64),air=z(),tick=z())

    def reset_mixed(self,s,park_mask,level,randomize,perturb=None):
        """Bank rows restore their physical snapshot; parking rows get a randomized layout.

        level in [0,1] scales the tool layout amplitude. Only rigid moves of
        resting tools before any contact; no object is moved after reset.
        """
        w,n = self.w,self.n
        w.sim.reset()
        for out,k in ((w.qpos,'qpos'),(w.qvel,'qvel'),(self.warm,'warm'),(self.prev,'prev'),
                      (w.ctrl,'ctrl'),(self.status,'status'),(self.touch,'touch'),(self.contacts.loads[:,:20],'loads')):
            out.copy_(s[k])
        self.contacts.loads[:,20].zero_()
        self.bad.zero_()
        self.strict_bad.zero_()
        self.invalid.zero_()
        self.broken.zero_()
        self.cause.zero_()
        self.contact_ms.zero_()
        self.capacity.zero_()
        self.peak.zero_()
        self.bed.reset(s)
        self.pressed.copy_(self.bed.bound & (self.contacts.loads[:,13:20].sum(1)>50))
        self.released.copy_(self.bed.bound & (self.contacts.loads[:,13:20].sum(1)<.5))
        self.speed.zero_()
        self.applied.zero_()
        # Bumpless transfer for bank rows (same as v1); tick-0 rows keep prev.
        w.sim.forward()
        ids = self.arms
        v = w.qvel[:,self.vel[ids]]
        eq = w.ctrl[:,ids]-(self.bias[:,self.vel[ids]]+self.kv[ids]*v)/self.kp[ids]
        self.prev[:,ids] = torch.where(s['tick'][:,None]>0,eq.clamp(self.lo[ids],self.hi[ids]),self.prev[:,ids])
        self.speed[:,ids] = (v*.001).clamp(-.0039,.0039)
        if perturb is not None and self.cfg.approach_noise>0 and perturb.any():
            qi = self.pos[ids]
            m = perturb[:,None]
            q = (w.qpos[:,qi]+m*self.cfg.approach_noise*torch.randn(n,len(ids),device=self.dev))
            q = q.clamp(self.lo[ids],self.hi[ids])
            w.qpos[:,qi] = torch.where(m,q,w.qpos[:,qi])
            w.qvel[:,self.vel[ids]] = torch.where(m,0.,w.qvel[:,self.vel[ids]])
            self.prev[:,ids] = torch.where(m,q,self.prev[:,ids])
            self.speed[:,ids] = torch.where(m,0.,self.speed[:,ids])
        noise = torch.rand(n,device=self.dev)
        strength = randomize*(noise>=.2).float()
        self.tamper_mass.copy_(self.mass0)
        self.tamper_inertia.copy_(self.inertia0)
        self.frict.copy_(self.frict0)
        self.frict[:,:,0] *= 1+strength[:,None]*torch.empty_like(self.frict[:,:,0]).uniform_(-.3,.3)
        self.ref.copy_(w.qpos.new_tensor(self.m.qpos0[-14:]))
        pk = park_mask.float()
        amp = strength*pk*level
        factor = 1+amp*torch.empty_like(amp).uniform_(-.15,.15)
        self.tamper_mass.mul_(factor)
        self.tamper_inertia.mul_(factor[:,None])
        for j in (w.qpos.shape[1]-14,w.qpos.shape[1]-7):
            w.qpos[:,j:j+2] += amp[:,None]*w.qpos.new_empty(n,2).uniform_(-self.cfg.tool_xy,self.cfg.tool_xy)
            yaw = amp*w.qpos.new_empty(n).uniform_(-self.cfg.tool_yaw,self.cfg.tool_yaw)
            turn = torch.stack((torch.cos(yaw/2),torch.zeros_like(yaw),torch.zeros_like(yaw),torch.sin(yaw/2)),1)
            q = quat_mul(turn,w.qpos[:,j+3:j+7])
            w.qpos[:,j+3:j+7] = q/q.norm(dim=1,keepdim=True)
        self.ref.copy_(torch.where(park_mask[:,None],w.qpos[:,-14:],self.ref))
        w.qpos[:,self.pos[17:]] += (amp*.5)[:,None]*torch.randn_like(w.ctrl[:,17:])*.005
        if park_mask.any():
            # The basket rotation/position history of the material model follows the moved tool.
            basket = w.qpos[:,-14:-7]
            self.bed.last.copy_(torch.where(park_mask[:,None],basket[:,:3].double(),self.bed.last))
            self.bed.rot.copy_(torch.where(park_mask[:,None,None],matrix(basket[:,3:7].double()),self.bed.rot))
        if getattr(self,'f_on',None) is not None:
            self.field_reset(park_mask)
        if getattr(self,'t_ref',None) is not None:
            self.tracker_reset(park_mask,s['tick'])
        self.push = w.qpos.new_zeros(n,3)
        self.push[:,:2] = w.qpos.new_empty(n,2).uniform_(-2.,2.)*strength[:,None]*(noise[:,None]>.7)
        self.push_at = torch.randint(0,20,(n,),device=self.dev)
        self.delay = (torch.rand(n,device=self.dev)<strength*.2)[:,None]
        self.last = w.qpos.new_zeros(n,36)
        self.count = 0
        self.ms = 0
        w.xfrc_applied.zero_()
        w.sim.forward()
        self.pose.copy_(w.qpos[:,-14:-7])
        self.potential = self.progress()
        # States already reached at the reset earn no bonus in this episode.
        self.latched.copy_(self.events())
        return self.observe()

    def events(self):
        loads = self.contacts.loads
        if self.grasp_offset is None or self.cfg.pregrasp_gain<=0:
            reach = (self.xyz[:,self.left]-self.geom[:,self.handle]).norm(dim=1)<.04
        else:
            reach = self.pregrasp()<self.cfg.pregrasp_reach
        touch = loads[:,:3].amax(1)>.2
        grip = loads[:,:3].amin(1)>.5
        st = self.status
        pos = self.pose[:,:3]
        level = 1-2*(self.pose[:,4:6]**2).sum(1)>=math.cos(math.radians(self.tol['level_deg']))
        off = pos-self.chute
        near = ((off[:,:2].norm(dim=1)<self.tol['seat_m'])&(off[:,2].abs()<self.tol['seat_z']) if self.tol['seat_z']>0
                else off.norm(dim=1)<self.tol['seat_m'])
        seated = (st[:,0]>0)&grip&level&near&(loads[:,3:5].sum(1)>self.tol['support'])
        return torch.stack((reach,touch,grip,st[:,0]>0,seated,st[:,2]>=3500,st[:,4]>0,
                            self.bed.bound,self.pressed,self.released),1)

    def step2(self,a):
        was = self.bad.clone()
        before = self.contact_ms.clone()
        if getattr(self,'r',None) is not None:
            a = self.retarget_action(a)
        if getattr(self,'t_ref',None) is not None:
            base = self.tracker_action()
            # Distillation: t_label is the tracker's command for this decision; with t_mix set, the
            # executed command is t_mix*tracker+(1-t_mix)*a (a is then a full command, not a residual).
            self.t_label = base
            mix = getattr(self,'t_mix',None)
            a = a*self.t_scale+base if mix is None else mix*base+(1-mix)*a
            self.t_k += 1
        obs,r,done = self.step(shape(a,self.cfg.hand_deadband))
        self.bad |= self.broken
        self.strict_bad |= self.broken
        done = self.bad.clone()
        obs = torch.where(self.broken[:,None],0.,obs)
        now = self.events()&~was[:,None]&~self.bad[:,None]
        new = now&~self.latched
        self.latched |= now
        cfg = self.cfg
        # v1 reward minus its own failure value, plus explicit costs and bonuses.
        touch = cfg.contact_cost*(self.contact_ms-before)/33.
        r = torch.where(self.bad&~was,-cfg.fail_cost,
                        torch.where(was,0.,r-cfg.time_cost-touch+(new.float()@self.bonus)))
        return obs,r,done,new


class DistillNet(torch.nn.Module):
    """Privileged teacher network: observation (+ cycle phase features) -> full AMO-36 command."""

    PHASE = 9

    def __init__(self,inputs):
        super().__init__()
        self.register_buffer('mean',torch.zeros(inputs))
        self.register_buffer('scale',torch.ones(inputs))
        self.net = torch.nn.Sequential(torch.nn.Linear(inputs,768),torch.nn.SiLU(),torch.nn.Linear(768,768),torch.nn.SiLU(),
                                       torch.nn.Linear(768,384),torch.nn.SiLU(),torch.nn.Linear(384,36))

    @staticmethod
    def phase(k,K):
        p = (k.float()/K)[:,None]
        j = torch.arange(1,5,device=k.device,dtype=torch.float32)[None]
        return torch.cat((p,torch.sin(2*math.pi*j*p),torch.cos(2*math.pi*j*p)),1)

    def forward(self,x):
        return self.net(((x-self.mean)/self.scale).clamp(-6,6))


class DistillGRU(torch.nn.Module):
    """Recurrent privileged teacher: the hidden state can carry what the tracker integrates
    (basket servo, seat offset, finger squeeze, approach correction)."""

    def __init__(self,inputs,hidden=512):
        super().__init__()
        self.register_buffer('mean',torch.zeros(inputs))
        self.register_buffer('scale',torch.ones(inputs))
        self.hidden = hidden
        self.enc = torch.nn.Sequential(torch.nn.Linear(inputs,512),torch.nn.SiLU())
        self.gru = torch.nn.GRU(512,hidden,batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Linear(hidden+512,384),torch.nn.SiLU(),torch.nn.Linear(384,36))

    def forward(self,x,h=None):
        """x (batch, time, inputs) -> commands (batch, time, 36), final hidden (1, batch, hidden)."""
        e = self.enc(((x-self.mean)/self.scale).clamp(-6,6))
        y,h = self.gru(e,h)
        return self.head(torch.cat((y,e),-1)),h


def distill_gru(env,starts,cfg,level,rand,out_path,label,keep=512,burn=32,span=64):
    """DAgger with a GRU student: full trajectories of the first `keep` worlds, truncated BPTT."""
    K = len(env.t_ref['goal'])
    T = cfg.eval_steps
    X,Y,M = [],[],[]
    net = None
    report = []

    def rollout(beta,collect,seed):
        torch.manual_seed(seed)
        c = np.zeros(len(STRATA),dtype=int)
        c[0] = env.n
        s,strata = starts.sample(c)
        env.reset_mixed(s,strata==0,level,rand)
        if cfg.audit_every>1:
            env.budget.fill_(1e9)
        obs = env.observe()
        env.t_mix = float(beta)
        h = None
        xs,ys,ms = [],[],[]
        t0 = time.monotonic()
        for t in range(T):
            x = torch.cat((obs,DistillNet.phase(env.t_k,K)),1)
            alive = ~env.bad
            with torch.no_grad():
                if net is not None and beta<1:
                    a,h = net(x[:,None],h)
                    a = a[:,0]
                else:
                    a = torch.zeros(env.n,36,device=env.dev)
            obs,_,_,_ = env.step2(a)
            if collect:
                xs.append(x[:keep].half())
                ys.append(env.t_label[:keep].float())
                ms.append(alive[:keep])
        env.check()
        env.t_mix = None
        if collect:
            X.append(torch.stack(xs))
            Y.append(torch.stack(ys))
            M.append(torch.stack(ms))
        r = dict(beta=beta,alive=round(float((~env.bad).float().mean()),4),
                 strict_alive=round(float((~env.strict_bad).float().mean()),4),
                 rates=dict(zip(EVENTS,np.round(env.latched.float().mean(0).cpu().numpy(),4).tolist(),strict=True)),
                 causes=dict(zip(CAUSES,torch.bincount(env.cause,minlength=len(CAUSES)).tolist(),strict=True)),
                 seconds=round(time.monotonic()-t0,1))
        print('DISTILL_ROLLOUT',label,json.dumps(r),flush=True)
        return r

    @torch.enable_grad()
    def fit(steps,batch=256):
        nonlocal net
        if net is None:
            xf = X[0].flatten(0,1).float()
            xf = xf[torch.randint(len(xf),(min(len(xf),400000),),device=env.dev)]
            net = DistillGRU(xf.shape[1]).to(env.dev)
            net.mean.copy_(xf.mean(0))
            net.scale.copy_(xf.std(0).clamp_min(1e-3))
        opt = torch.optim.AdamW(net.parameters(),lr=6e-4,weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        L = burn+span
        t0 = time.monotonic()
        for i in range(steps):
            j = int(torch.randint(len(X),()))
            w = torch.randint(X[j].shape[1],(batch,),device=env.dev)
            s0 = torch.randint(-burn,X[j].shape[0]-L+1,(batch,),device=env.dev)
            tt = (s0[:,None]+torch.arange(L,device=env.dev)[None]).clamp_min(0)
            x,y,m = X[j][tt,w[:,None]].float(),Y[j][tt,w[:,None]],M[j][tt,w[:,None]]
            m = m&(torch.arange(L,device=env.dev)[None]>=burn)&(s0[:,None]+torch.arange(L,device=env.dev)[None]>=0)
            pred,_ = net(x)
            loss = ((pred-y).square().mean(-1)*m).sum()/m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            sched.step()
        print('DISTILL_FIT',label,json.dumps(dict(sequences=sum(x_.shape[1] for x_ in X),loss=float(loss),
                                                  seconds=round(time.monotonic()-t0,1))),flush=True)
        return float(loss)

    report.append(dict(stage='tracker',**rollout(1.,True,EVAL_SEED)))
    for it,beta in enumerate((.5,.2,0.)):
        loss = fit(3000 if it==0 else 2000)
        report.append(dict(stage=f'dagger{it}',loss=loss,**rollout(beta,True,EVAL_SEED+1+it)))
    loss = fit(3000)
    report.append(dict(stage='final',loss=loss,**rollout(0.,False,EVAL_SEED+17)))
    out_path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict=net.state_dict(),kind='gru',inputs=int(net.mean.shape[0]),hidden=net.hidden,phase_rows=K,
                    phase=DistillNet.PHASE,config=asdict(cfg),report=report,label=label),out_path)
    print('DISTILL_SAVED',str(out_path),flush=True)
    return report


def distill(env,starts,cfg,level,rand,out_path,label):
    """DAgger: the scripted tracker labels every visited state; the network increasingly drives."""
    K = len(env.t_ref['goal'])
    T = cfg.eval_steps
    stride = 3
    X,Y = [],[]
    net = None
    report = []

    def rollout(beta,collect,seed):
        torch.manual_seed(seed)
        c = np.zeros(len(STRATA),dtype=int)
        c[0] = env.n
        s,strata = starts.sample(c)
        env.reset_mixed(s,strata==0,level,rand)
        if cfg.audit_every>1:
            env.budget.fill_(1e9)
        obs = env.observe()
        env.t_mix = float(beta)
        t0 = time.monotonic()
        for t in range(T):
            x = torch.cat((obs,DistillNet.phase(env.t_k,K)),1)
            alive = ~env.bad
            with torch.no_grad():
                a = net(x) if (net is not None and beta<1) else torch.zeros(env.n,36,device=env.dev)
            obs,_,_,_ = env.step2(a)
            if collect and t%stride==0 and alive.any():
                X.append(x[alive].half())
                Y.append(env.t_label[alive].float())
        env.check()
        env.t_mix = None
        r = dict(beta=beta,alive=round(float((~env.bad).float().mean()),4),
                 strict_alive=round(float((~env.strict_bad).float().mean()),4),
                 rates=dict(zip(EVENTS,np.round(env.latched.float().mean(0).cpu().numpy(),4).tolist(),strict=True)),
                 causes=dict(zip(CAUSES,torch.bincount(env.cause,minlength=len(CAUSES)).tolist(),strict=True)),
                 seconds=round(time.monotonic()-t0,1))
        print('DISTILL_ROLLOUT',label,json.dumps(r),flush=True)
        return r

    @torch.enable_grad()
    def fit(steps):
        nonlocal net
        x = torch.cat(X)
        y = torch.cat(Y)
        if net is None:
            net = DistillNet(x.shape[1]).to(env.dev)
            xf = x[torch.randint(len(x),(min(len(x),400000),),device=env.dev)].float()
            net.mean.copy_(xf.mean(0))
            net.scale.copy_(xf.std(0).clamp_min(1e-3))
        opt = torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        t0 = time.monotonic()
        for i in range(steps):
            idx = torch.randint(len(x),(8192,),device=env.dev)
            loss = (net(x[idx].float())-y[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        print('DISTILL_FIT',label,json.dumps(dict(samples=len(x),loss=float(loss),seconds=round(time.monotonic()-t0,1))),flush=True)
        return float(loss)

    report.append(dict(stage='tracker',**rollout(1.,True,EVAL_SEED)))
    for it,beta in enumerate((.5,.2,0.)):
        loss = fit(6000 if it==0 else 4000)
        report.append(dict(stage=f'dagger{it}',loss=loss,**rollout(beta,True,EVAL_SEED+1+it)))
    loss = fit(6000)
    report.append(dict(stage='final',loss=loss,**rollout(0.,False,EVAL_SEED+17)))
    out_path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state_dict=net.state_dict(),inputs=int(net.mean.shape[0]),phase_rows=K,phase=DistillNet.PHASE,
                    config=asdict(cfg),report=report,label=label),out_path)
    print('DISTILL_SAVED',str(out_path),flush=True)
    return report


class Curriculum:
    """Per-stratum success EMA -> sampling weights, optional frontier unlocking. Logged every update."""

    def __init__(self,names,available,frontier=0,promote=.5):
        self.names = list(names)
        self.available = np.asarray(available,dtype=bool)
        self.success = np.full(len(names),.5)
        self.seen = np.zeros(len(names),dtype=np.int64)
        self.promote = promote
        # Index 0 is the synthetic parking start; 1.. are the bank skills in cycle order.
        self.open = len(names) if not frontier else min(len(names),1+frontier)
        self.measured = np.zeros(len(names),dtype=bool)

    def weights(self):
        s = self.success
        w = (.2+(1-s)+2*s*(1-s))*self.available
        w[self.open:] = 0
        return w/w.sum()

    def advance(self):
        newest = self.open-1
        if self.open<len(self.names) and self.measured[newest] and self.success[newest]>=self.promote:
            self.open += 1
            return self.names[self.open-1]
        return None

    def allocate(self,n,gen):
        counts = np.floor(self.weights()*n).astype(int)
        left = n-counts.sum()
        if left:
            extra = gen.choice(len(counts),size=left,p=self.weights())
            np.add.at(counts,extra,1)
        return counts

    def update(self,strata,success):
        for i in range(len(self.names)):
            mask = strata==i
            if mask.any():
                rate = float(success[mask].mean())
                k = int(mask.sum())
                alpha = min(.5,k/400)
                if not self.measured[i]:
                    self.success[i] = rate
                    self.measured[i] = True
                else:
                    self.success[i] = (1-alpha)*self.success[i]+alpha*rate
                self.seen[i] += k


class Starts:
    """Parking (synthetic, tick 0) plus physical bank rows for the domain scene."""

    def __init__(self,env: Cycle2,bank: Bank | None):
        self.env,self.bank = env,bank
        self.park = env.parking_state()
        self.available = [True]+[bank is not None]*len(SKILLS)

    def sample(self,counts):
        env = self.env
        strata = torch.as_tensor(np.repeat(np.arange(len(counts)),counts),device=env.dev)
        strata = strata[torch.randperm(env.n,device=env.dev)]
        s = {k:v.clone() for k,v in self.park.items()}
        self.rows = torch.zeros(env.n,dtype=torch.long,device=env.dev)
        self.missing = []
        if self.bank is not None:
            rows = torch.zeros(env.n,dtype=torch.long,device=env.dev)
            for i,ids in enumerate(self.bank.ids):
                mask = strata==i+1
                k = int(mask.sum())
                if k:
                    rows[mask] = ids[torch.randint(len(ids),(k,),device=ids.device)]
            take = strata>0
            self.rows = torch.where(take,rows,-1)
            self.missing = sorted(set(self.bank.data)-set(s))
            for k,v in self.bank.data.items():
                if k in s:
                    s[k][take] = v[rows[take]].to(s[k].dtype)
        return s,strata


def colored(steps,n,d,beta,device):
    """Unit-variance Gaussian sequences (steps, n, d) with a 1/f^beta power spectrum along time."""
    if beta<=0:
        return torch.randn(steps,n,d,device=device)
    f = torch.fft.rfftfreq(steps,device=device)
    f[0] = f[1]
    scale = f**(-beta/2)
    spec = torch.complex(torch.randn(len(f),n,d,device=device),torch.randn(len(f),n,d,device=device))*scale[:,None,None]
    x = torch.fft.irfft(spec,n=steps,dim=0)
    return x/x.std(0,keepdim=True).clamp_min(1e-6)


def gae(reward,value,terminal,following,gamma,lam):
    adv = torch.empty_like(reward)
    carry = torch.zeros_like(following)
    for t in reversed(range(len(reward))):
        carry = reward[t]-value[t]+gamma*(~terminal[t])*(following+lam*carry)
        adv[t] = carry
        following = value[t]
    return adv


@torch.no_grad()
def rollout(env: Cycle2,starts: Starts,net,counts,steps,level,cfg,explore=True,randomize=1.):
    s,strata = starts.sample(counts)
    x = env.reset_mixed(s,strata==0,level,randomize,perturb=(strata==1) if explore else None)
    phi0 = env.potential.clone()
    rows = []
    total = x.new_zeros(env.n)
    gained = torch.zeros(env.n,len(EVENTS),dtype=torch.bool,device=env.dev)
    eps = colored(steps,env.n,36,cfg.noise_beta,env.dev) if explore else None
    for i in range(steps):
        mu,value = net(x)
        a = mu+net.log_std.exp()*eps[i] if explore else mu
        valid = ~env.bad
        nxt,r,done,new = env.step2(a)
        total += r
        gained |= new
        if explore:
            rows.append((x,a,log_prob(mu,net.log_std,a),value,r,done,valid))
        x = nxt
        if i%6==5 and done.all().item():
            break
    env.check()
    if not total.isfinite().all() or not x.isfinite().all():
        raise FloatingPointError('Nonfinite training data')
    alive = ~env.bad
    progress = env.potential-phi0
    success = alive&((progress>=.5)|gained.any(1))
    info = dict(steps=i+1,alive=alive,success=success,gained=gained,strata=strata,
                return_mean=total.mean().item(),reached=env.latched.clone(),broken=int(env.broken.sum()),
                contact_ms=round(float(env.contact_ms.mean()),2),
                causes=dict(zip(CAUSES,torch.bincount(env.cause,minlength=len(CAUSES)).tolist(),strict=True)))
    if not explore:
        return None,info
    obs,act,old,value,reward,terminal,valid = (torch.stack(p) for p in zip(*rows,strict=True))
    adv = gae(reward,value,terminal,net(x)[1],cfg.gamma,cfg.lam)
    info['transitions'] = int(valid.sum())
    return (obs[valid],act[valid],old[valid],(value+adv)[valid],adv[valid]),info


def learn(batch,net,opt,bank,bc_coef,cfg,actor_on):
    x,a,old,returns,adv = batch
    if len(adv)<2:
        raise RuntimeError('No valid transitions')
    adv = (adv-adv.mean())/(adv.std()+1e-8)
    kls,clip = [],[]
    epochs = 0
    for _ in range(4):
        for ix in torch.randperm(len(x),device=x.device).split(8192):
            mu,v = net(x[ix])
            logratio = log_prob(mu,net.log_std,a[ix])-old[ix]
            ratio = logratio.exp()
            obj = torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            kls.append(((ratio-1)-logratio).mean().detach())
            clip.append(((ratio-1).abs()>.2).float().mean().detach())
            loss = .5*(v-returns[ix]).square().mean()
            if actor_on:
                loss = loss-obj.mean()-.0005*net.log_std.sum()
                if bc_coef>0:
                    loss = loss+bc_coef*imitation(net,bank,1024)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                net.log_std.clamp_(cfg.log_std_min,-1.6)
        epochs += 1
        kl = torch.stack(kls[-max(1,len(kls)//epochs):]).mean().item()
        if not np.isfinite(kl):
            raise FloatingPointError('Nonfinite KL')
        if actor_on and kl>2*cfg.target_kl:
            break
    return dict(kl=kl,clip=torch.stack(clip).mean().item(),epochs=epochs)


def velocity_features():
    """Indices of velocity inputs: joint velocities, base twist, tool twists."""
    from coforobo.expert.v5 import OBS
    return torch.cat((torch.arange(45,90),torch.arange(OBS+7,OBS+25)))


def clone(net,bank,cfg):
    net.mean.copy_(bank.x.mean(0))
    net.scale.copy_(bank.x.std(0).clamp_min(.02))
    opt = torch.optim.AdamW(net.actor.parameters(),lr=5e-4,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg.bc_updates)
    sigma = torch.full_like(net.scale,cfg.bc_noise)
    sigma[velocity_features().to(sigma.device)] = max(cfg.bc_noise,cfg.bc_vel_noise)
    for _ in range(cfg.bc_updates):
        ids = torch.randint(len(bank.x),(1024,),device=bank.x.device)
        x = bank.x[ids]
        x = x+sigma*net.scale*torch.randn_like(x)
        mu,_ = net(x)
        loss = (mu[:,:28]-bank.y[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.actor.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
    with torch.no_grad():
        return (net(bank.x)[0][:,:28]-bank.y).square().mean().item()


@torch.no_grad()
def viability(env,starts,steps=60):
    """Hold-still survival per stratum under the strict rule, no randomization.

    A bank start that cannot survive 2 s of zero commands is a defect of the start
    (restore or task rule), not something a policy can learn from.
    """
    budget = env.budget.clone()
    env.budget.zero_()
    counts = np.full(len(STRATA),env.n//len(STRATA))
    counts[0] += env.n-counts.sum()
    counts[~np.asarray(starts.available)] = 0
    counts[0] += env.n-counts.sum()
    try:
        s,strata = starts.sample(counts)
        env.reset_mixed(s,strata==0,0.,0.)
        a = torch.zeros(env.n,36,device=env.dev)
        for _ in range(steps):
            env.step2(a)
        env.check()
    finally:
        env.budget.copy_(budget)
    alive = (~env.bad).cpu().numpy()
    st = strata.cpu().numpy()
    return {name:round(float(alive[st==i].mean()),3) for i,name in enumerate(STRATA) if (st==i).any()}


@torch.no_grad()
def evaluate(env,starts,net,cfg,nominal=False):
    """Deterministic, from parking, fixed tool layouts (same RNG stream every call).

    nominal: tools at the scene's own layout (no shift/turn); physics randomization unchanged.
    """
    state = torch.cuda.get_rng_state()
    cpu = torch.get_rng_state()
    torch.manual_seed(EVAL_SEED)
    saved = (env.cfg.tool_xy,env.cfg.tool_yaw)
    env.cfg.tool_xy,env.cfg.tool_yaw = (0.,0.) if nominal else (cfg.eval_xy,cfg.eval_yaw)
    budget = env.budget.clone()
    env.budget.zero_()
    try:
        counts = np.zeros(len(STRATA),dtype=int)
        counts[0] = env.n
        _,info = rollout(env,starts,net,counts,cfg.eval_steps,1.,cfg,explore=False,randomize=1.)
    finally:
        env.cfg.tool_xy,env.cfg.tool_yaw = saved
        env.budget.copy_(budget)
        torch.cuda.set_rng_state(state)
        torch.set_rng_state(cpu)
    reached = info['reached'].float().mean(0).tolist()
    return dict(worlds=env.n,decisions=info['steps'],alive=float(info['alive'].float().mean()),broken=info['broken'],
                causes=info['causes'],
                rates=dict(zip(EVENTS,reached,strict=True)),return_mean=info['return_mean'])


def train(banks,root: Path,commit,cfg: Config,*,worlds=2048,seconds=3600,seed=4217,qualify=True,
          label=''):
    start = time.monotonic()
    deadline = start+seconds
    if cfg.trial<cfg.eval_steps:
        raise ValueError('Parking trials shorter than the evaluation horizon')
    if not 60<=seconds<=6000 or worlds!=2048:
        raise ValueError('Invalid budget')
    loaded = [load_bank(raw) for raw in banks]
    domain = loaded[0][0] if loaded else 17980019
    digest = hashlib.sha256(b''.join(hashlib.sha256(b).digest() for b in banks)).hexdigest()
    folder = root/uuid.uuid4().hex
    folder.mkdir(parents=True,exist_ok=False)
    if cfg.bc and not loaded:
        raise ValueError('BC mode requires at least one bank')
    wp.init()
    stream = torch.cuda.Stream()
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
        env = Cycle2(worlds,domain,cfg)
        bank = None
        seeds = []
        if loaded:
            from coforobo_h2 import drives

            from coforobo.env.bare import BareStation
            from coforobo.expert.v5_scene import StationGeometry
            from experiments.probes.cycle_labels import align
            for k,(key,data,bins) in enumerate(loaded):
                if key in seeds or key==17980086:
                    raise ValueError('Repeated scene or evaluation leakage')
                seeds.append(key)
                model,_ = BareStation.draw(key).build()
                drives.apply(model)
                if 'motor_goal' not in data:
                    data['motor_goal'] = align(model,data)
                part = Bank(env,data,bins,None if k==0 else StationGeometry(model,env.dev))
                if bank is None:
                    bank = part
                else:
                    # Extra scenes: supervised rows only. Never restore their contact states here.
                    bank.x = torch.cat((bank.x,part.x))
                    bank.y = torch.cat((bank.y,part.y))
        if bank is not None:
            bank.y = unshape(bank.y,cfg.hand_deadband,cfg.hand_label_tol)
        grasp = env.set_grasp(bank) if bank is not None and cfg.pregrasp_gain>0 else None
        starts = Starts(env,bank)
        hold = {}
        if bank is not None and cfg.viable>0:
            hold = viability(env,starts)
            for i,name in enumerate(STRATA):
                if i>0 and hold.get(name,0.)<cfg.viable:
                    starts.available[i] = False
        if cfg.field:
            if bank is None or cfg.bc:
                raise ValueError('Field residual needs banks and no BC')
            with torch.enable_grad():
                field = fit_field(loaded,env.amo,env.dev)
            d0 = loaded[0][1]
            env.set_field_reference(torch.as_tensor(d0['motor_goal'][0],device=env.dev)[env.amo],
                                    torch.as_tensor(d0['qpos'][0,-14:-7]))
            if cfg.retarget:
                dm,_ = BareStation.draw(domain).build()
                drives.apply(dm)
                g = int(np.flatnonzero(d0['loads'][:,:3].min(1)>.5)[0])
                env.set_retarget(retarget_constants(dm,d0['qpos'][g],env.amo.cpu().numpy()))
            net = FieldResidual(field,cfg.hand_deadband,cfg.hand_label_tol).cuda()
        elif cfg.tracker:
            if bank is None or cfg.bc:
                raise ValueError('Tracker residual needs banks and no BC')
            dm,_ = BareStation.draw(domain).build()
            drives.apply(dm)
            env.set_tracker(tracker_reference(dm,loaded[0][1],env.amo.cpu().numpy(),cfg.tracker_rows,cfg.tracker_fade,cfg.tracker_freeze_right,cfg.tracker_fadein_rows,cfg.tracker_limit_weight),
                            cfg.tracker_retarget)
            if cfg.tracker_servo_from>0 and cfg.tracker_servo_ref=='nominal':
                env.record_nominal(starts)
            net = Policy().cuda()
        else:
            net = Policy().cuda()
        with torch.no_grad():
            net.log_std.fill_(cfg.log_std0)
            if cfg.log_std_body:
                net.log_std[14:] = cfg.log_std_body
        mse = None
        if cfg.init:
            state = torch.load(cfg.init,map_location='cuda:0',weights_only=False)
            if state['task']!=TASK or state['domain']!=domain:
                raise ValueError('Checkpoint from another task or domain')
            net.load_state_dict(state['net'])
        elif cfg.bc:
            mse = clone(net,bank,cfg)
        else:
            # Observation statistics only (no action labels): bank states if any, else parking rollouts.
            if bank is not None:
                xs = bank.x
            else:
                xs = []
                for _ in range(3):
                    counts = np.zeros(len(STRATA),dtype=int)
                    counts[0] = env.n
                    s,strata = starts.sample(counts)
                    x = env.reset_mixed(s,strata==0,1.,1.)
                    for _ in range(20):
                        x,_,_,_ = env.step2(.3*torch.randn(env.n,36,device=env.dev))
                        xs.append(x)
                xs = torch.cat(xs)
            net.mean.copy_(xs.mean(0))
            net.scale.copy_(xs.std(0).clamp_min(.02))
        opt = torch.optim.AdamW([{'params':net.actor.parameters(),'lr':cfg.lr_actor},
                                 {'params':net.critic.parameters(),'lr':cfg.lr_critic},
                                 {'params':[net.log_std],'lr':cfg.lr_std}],fused=True,weight_decay=0.)
        lr = cfg.lr_actor

        def save(update):
            path = folder/f'update-{update:05}.pt'
            tmp = folder/'latest.tmp'
            torch.save(dict(task=TASK,update=update,net=net.state_dict(),optimizer=opt.state_dict(),mse=mse,
                            digest=digest,runtime=env.runtime,domain=domain,bc_seeds=seeds,worlds=worlds,
                            seed=seed,config=asdict(cfg)),tmp)
            tmp.replace(path)
            commit()
            print('CHECKPOINT',path,flush=True)
            return str(path)

        def log(row):
            row['seconds'] = round(time.monotonic()-start,2)
            with (folder/'metrics.jsonl').open('a') as f:
                print(json.dumps(row,allow_nan=False),file=f)
            print('METRIC',json.dumps(row),flush=True)

        curriculum = Curriculum(STRATA,starts.available,cfg.frontier,cfg.promote)
        log(dict(task=TASK,label=label,run=folder.name,domain=domain,bc_seeds=seeds,worlds=worlds,bc_mse=mse,
                 bc_rows=0 if bank is None else len(bank.x),config=asdict(cfg),hold=hold,grasp_offset=grasp,
                 hand_label_moving=None if bank is None else float((bank.y[:,:14]!=0).float().mean()),
                 strata=[n for n,a in zip(STRATA,starts.available,strict=True) if a]))
        t_eval = time.monotonic()
        before = evaluate(env,starts,net,cfg)
        t_eval = time.monotonic()-t_eval
        log(dict(evaluation='initial',update=0,eval_s=round(t_eval,1),**before))
        if cfg.nominal_eval:
            t0 = time.monotonic()
            before_nominal = evaluate(env,starts,net,cfg,nominal=True)
            t_eval += time.monotonic()-t0
            log(dict(evaluation='initial_nominal',update=0,**before_nominal))
        last = save(0)
        # Always leave time for the paired final evaluation (and the audit when requested).
        reserve = 1.3*t_eval+(240 if qualify else 30)
        slowest = 0.
        update = 0
        transitions = 0
        marks = sorted(cfg.eval_at)
        discarded = 0
        while True:
            now = time.monotonic()
            if marks and now-start>=marks[0]:
                marks.pop(0)
                mid = evaluate(env,starts,net,cfg)
                log(dict(evaluation='mark',update=update,**mid))
                save(update)
                continue
            if now+1.3*slowest+reserve>=deadline:
                break
            update += 1
            tick = now
            torch.manual_seed(seed+update)
            frac = (now-start)/seconds
            level = min(1.,frac/cfg.ramp_frac) if cfg.ramp_frac>0 else min(1.,.25+.75*update/cfg.ramp)
            budget = cfg.contact_budget*float(np.clip((cfg.strict_at-frac)/(cfg.strict_at-cfg.relax_until),0.,1.))
            env.budget.fill_(budget)
            trial = update%cfg.trial_every==0
            if trial:
                counts = np.zeros(len(STRATA),dtype=int)
                counts[0] = env.n
                steps = cfg.trial
            else:
                counts = curriculum.allocate(env.n,gen)
                steps = cfg.horizon
            try:
                batch,info = rollout(env,starts,net,counts,steps,level,cfg)
            except RuntimeError as exc:
                # Truncated contacts invalidate the whole batch: discard it, never train on it.
                if 'Shared Warp contact capacity' not in str(exc):
                    raise
                discarded += 1
                log(dict(update=update,discarded=discarded,reason=str(exc),trial=trial))
                if discarded>20:
                    raise
                update -= 1
                continue
            actor_on = not ((cfg.bc or cfg.field or cfg.tracker) and update<=cfg.critic_warmup)
            k = update-(cfg.critic_warmup if cfg.bc else 0)
            bc_coef = cfg.bc_weight*max(0.,1-k/cfg.bc_anneal) if cfg.bc else 0.
            for g in opt.param_groups[:1]+opt.param_groups[2:]:
                g['lr'] = (lr if g is opt.param_groups[0] else cfg.lr_std) if actor_on else 0.
            stats = learn(batch,net,opt,bank,bc_coef,cfg,actor_on)
            if actor_on:
                if stats['kl']>2*cfg.target_kl:
                    lr = max(1e-5,lr/1.3)
                elif stats['kl']<cfg.target_kl/2:
                    lr = min(3e-4,lr*1.1)
            strata = info['strata'].cpu().numpy()
            success = info['success'].cpu().numpy()
            unlocked = None
            if not trial:
                curriculum.update(strata,success)
                unlocked = curriculum.advance()
            transitions += info['transitions']
            elapsed = time.monotonic()-tick
            slowest = max(slowest,elapsed)
            by = {}
            for i,name in enumerate(STRATA):
                mask = strata==i
                if mask.any():
                    by[name] = dict(n=int(mask.sum()),alive=round(float(info['alive'].cpu().numpy()[mask].mean()),3),
                                    success=round(float(success[mask].mean()),3))
            gained = info['gained'].float().sum(0).tolist()
            log(dict(update=update,trial=trial,iteration_s=round(elapsed,2),steps=info['steps'],level=round(level,3),
                     lr=lr,sigma=float(net.log_std.exp().mean()),bc_coef=bc_coef,actor=actor_on,
                     return_mean=info['return_mean'],transitions=info['transitions'],broken=info['broken'],
                     causes=info['causes'],contact_ms=info['contact_ms'],budget=round(budget,1),**stats,
                     events=dict(zip(EVENTS,gained,strict=True)),by_start=by,
                     weights=dict(zip(STRATA,np.round(curriculum.weights(),3).tolist(),strict=True)),
                     open=curriculum.open,unlocked=unlocked))
            if update%5==0:
                last = save(update)
        if update%5:
            last = save(update)
        after = evaluate(env,starts,net,cfg)
        log(dict(evaluation='final',update=update,**after))
        if cfg.nominal_eval:
            after_nominal = evaluate(env,starts,net,cfg,nominal=True)
            log(dict(evaluation='final_nominal',update=update,**after_nominal))
        report = dict(task=TASK,label=label,run=folder.name,checkpoint=last,updates=update,transitions=transitions,
                      discarded_batches=discarded,
                      initial=before,final=after,bc_mse=mse,
                      nominal=dict(initial=before_nominal,final=after_nominal) if cfg.nominal_eval else None,bc_seeds=seeds,certified=False,
                      elapsed_s=time.monotonic()-start)
        if qualify and deadline-time.monotonic()>30:
            from coforobo.expert.cycle_audit import audit
            policy = (FieldAudit(net,env.amo.cpu(),cfg.field_lift,cfg.hand_deadband,env) if cfg.field
                      else TrackerAudit(net,env,cfg.hand_deadband) if cfg.tracker
                      else Shaped(net,cfg.hand_deadband))
            judge = audit(policy,17980086,deadline)
            report.update(audit=judge,certified=judge['physical'],elapsed_s=time.monotonic()-start)
            log(dict(audit=judge))
        (folder/'result.json').write_text(json.dumps(report,indent=2))
        commit()
        return report



def _hand(env):
    """Left hand mount to handle centre, per finger handle loads, finger joint goals."""
    reach = (env.xyz[:,env.left]-env.geom[:,env.handle]).norm(dim=1)
    return reach,env.contacts.loads[:,:3]


@torch.no_grad()
def geometry(env,bank):
    """Hand-handle distance of the demonstrator: all rows, rows with a grip, first grip row."""
    data = bank.data
    rows = len(data['tick'])
    reach,grip = [],[]
    for lo in range(0,rows,env.n):
        ids = torch.arange(lo,min(rows,lo+env.n),device=env.dev)
        ids = torch.cat((ids,ids[-1:].expand(env.n-len(ids))))
        s = {k:v[ids] for k,v in data.items()}
        env.reset_mixed(s,torch.zeros(env.n,dtype=torch.bool,device=env.dev),0.,0.)
        d,_ = env.pregrasp() if env.grasp_offset is not None else _hand(env)[0],None
        k = min(env.n,rows-lo)
        reach.append(d[:k])
        grip.append((s['loads'][:k,:3].amin(1)>.5))
    reach,grip = torch.cat(reach),torch.cat(grip)
    tick = data['tick'][:rows]
    first = int(torch.nonzero(grip)[0]) if grip.any() else -1
    q = torch.tensor([.05,.5,.95],device=env.dev)
    return dict(rows=rows,grip_rows=int(grip.sum()),first_grip_row=first,
                first_grip_tick=float(tick[first]) if first>=0 else None,
                reach_at_first_grip=float(reach[first]) if first>=0 else None,
                reach_grip_q=torch.quantile(reach[grip],q).tolist() if grip.any() else None,
                reach_min_all=float(reach.min()),
                reach_before_grip=reach[max(0,first-60):first+1:10].tolist() if first>=0 else None)


@torch.no_grad()
def finger_goals(env,starts,bank,net):
    """Left-hand finger goals (AMO 0:7, rad) of the demonstrator vs the deterministic policy."""
    left = env.amo[:7]
    goal = bank.data['prev'][:,left]
    grip = torch.nonzero(bank.data['loads'][:,:3].amin(1)>.5).flatten()
    first = int(grip[0])
    demo = {f'row{i}':[round(float(v),3) for v in goal[i]] for i in (0,30,60,90,first-30,first-10,first,first+30)}
    torch.manual_seed(EVAL_SEED)
    c = np.zeros(len(STRATA),dtype=int)
    c[0] = env.n
    s,strata = starts.sample(c)
    x = env.reset_mixed(s,strata==0,0.,1.)
    budget = env.budget.clone()
    env.budget.fill_(1e9)
    policy = {}
    try:
        for t in range(150):
            x,_,_,_ = env.step2(net(x)[0])
            if t%30==29:
                policy[f'{(t+1)/30:.0f}s'] = [round(float(v),3) for v in env.prev[:,left].median(0).values]
    finally:
        env.budget.copy_(budget)
    moving = (bank.y[:,:7]!=0).any(1)
    return dict(first_grip_row=first,demo=demo,policy=policy,
                moving_rows_before_grip=int(moving[:first].sum()),moving_rows=int(moving.sum()))


@torch.no_grad()
def trace(env,starts,net,level,steps=330):
    """Deterministic policy from parking: timeline of reach, finger contacts, grip, survival."""
    torch.manual_seed(EVAL_SEED)
    budget = env.budget.clone()
    env.budget.zero_()
    c = np.zeros(len(STRATA),dtype=int)
    c[0] = env.n
    s,strata = starts.sample(c)
    x = env.reset_mixed(s,strata==0,level,1.)
    rows = []
    best = torch.full((env.n,),9.,device=env.dev)
    fingers = torch.zeros(env.n,3,dtype=torch.bool,device=env.dev)
    try:
        for t in range(steps):
            x,_,_,_ = env.step2(net(x)[0])
            d,f = _hand(env)
            alive = ~env.bad
            best = torch.minimum(best,torch.where(alive,d,best))
            fingers |= (f>.2)&alive[:,None]
            if t%15==14:
                rows.append(dict(t=round((t+1)/30,1),alive=round(float(alive.float().mean()),3),
                                 reach_med=round(float(d[alive].median()) if alive.any() else -1,4),
                                 thumb_middle_index=[round(float(v),3) for v in ((f>.2)&alive[:,None]).float().mean(0)],
                                 grip=round(float(((f>.5).all(1)&alive).float().mean()),3)))
    finally:
        env.budget.copy_(budget)
    q = torch.tensor([.05,.5,.95],device=env.dev)
    return dict(timeline=rows,closest_q=torch.quantile(best,q).tolist(),
                ever_touched=[round(float(v),3) for v in fingers.float().mean(0)],
                causes=dict(zip(CAUSES,torch.bincount(env.cause,minlength=len(CAUSES)).tolist(),strict=True)))


@torch.no_grad()
def pairs(env,starts,net,cfg,steps=240):
    """Non-whitelisted contact pairs (body names) of the deterministic policy from parking."""
    m = env.m
    d = env.w.sim.wp_data
    lookup = wp.to_torch(env.contacts.lookup)
    geom = wp.to_torch(d.contact.geom)
    world = wp.to_torch(d.contact.worldid)
    nacon = wp.to_torch(d.nacon)
    counts = np.zeros(len(STRATA),dtype=int)
    counts[0] = env.n
    s,strata = starts.sample(counts)
    x = env.reset_mixed(s,strata==0,1.,1.)
    seen = {}
    budget = env.budget.clone()
    env.budget.fill_(1e9)
    try:
        for t in range(steps):
            x,_,_,_ = env.step2(net(x)[0])
            k = int(nacon[0])
            g = geom[:k].long()
            ok = (g>=0).all(1)
            g,wid = g[ok],world[:k][ok].long()
            bad = lookup[g[:,0],g[:,1]]==20
            for (a,b),w in zip(g[bad].tolist(),wid[bad].tolist(),strict=True):
                key = '/'.join(sorted((m.body(int(m.geom_bodyid[a])).name,m.body(int(m.geom_bodyid[b])).name)))
                entry = seen.setdefault(key,{'worlds':set(),'first':t})
                entry['worlds'].add(w)
    finally:
        env.budget.copy_(budget)
    return {k:dict(worlds=len(v['worlds']),first=v['first']) for k,v in
            sorted(seen.items(),key=lambda kv:-len(kv[1]['worlds']))[:25]}


def fit_field(loaded,amo,dev,seed=4217,iters=4500):
    """cycle_field's denoising command-space field on the first 8 s of every bank (same recipe)."""
    from experiments.probes.cycle_field import Field, scene
    contexts,positions,labels = [],[],[]
    for _,data,_ in loaded:
        p = torch.as_tensor(data['motor_goal'][:241],device=dev,dtype=torch.float32)[:,amo]
        pose = torch.as_tensor(data['qpos'][:1,-14:-7],device=dev,dtype=torch.float32)
        contexts.append(scene(pose).expand(240,-1))
        positions.append(p[:-1]-p[0])
        labels.append(torch.diff(p,dim=0)/.1)
    s,x,y = map(torch.cat,(contexts,positions,labels))
    gen = torch.Generator(device=dev).manual_seed(seed)
    torch.manual_seed(seed)
    net = Field().to(dev)
    opt = torch.optim.AdamW(net.parameters(),lr=1e-3,fused=True)
    for it in range(iters):
        if it in (2500,3500,4200):
            opt.param_groups[0]['lr'] *= .25
        idx = torch.randint(len(x),(512,),device=dev,generator=gen)
        t = y[idx]
        noise = torch.randn(t.shape,device=dev,generator=gen)*.02
        u = t/t.norm(dim=1,keepdim=True).clamp_min(.01)
        noise = noise-u*(u*noise).sum(1,keepdim=True)
        if it>=3500:
            noise *= .35
        loss = (net((x[idx]+noise)*3,s[idx])-t+.18*noise/.1).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


class FieldDriver:
    """Runs the field in the batched env: command-space state since the reset, initial basket pose."""

    def __init__(self,field,env,cfg):
        from experiments.probes.cycle_field import scene
        self.field,self.env,self.cfg = field,env,cfg
        self.initial = env.prev[:,env.amo].clone()
        self.context = scene(env.w.qpos[:,-14:-7])

    def __call__(self):
        env = self.env
        a = torch.zeros(env.n,36,device=env.dev)
        a[:,:28] = self.field((env.prev[:,env.amo]-self.initial)*3,self.context)
        # The env's finger dead zone is part of the interface: pre-compensate it.
        return unshape(a,self.cfg.hand_deadband,self.cfg.hand_label_tol)


@torch.no_grad()
def probe(banks,cfg: Config,*,worlds=2048,steps=60,seed=4217,modes=('hold','replay','policy')):
    """Per stratum: who survives a reset followed by (hold | demonstrator replay | BC policy), and why not."""
    out = {}
    wp.init()
    stream = torch.cuda.Stream()
    torch.manual_seed(seed)
    with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
        loaded = [load_bank(raw) for raw in banks]
        if cfg.probe_scene==17980086:
            raise ValueError('Reserved evaluation scene')
        env = Cycle2(worlds,cfg.probe_scene or loaded[0][0],cfg)
        if cfg.audit_every>1:
            env.audit_every.fill_(cfg.audit_every)
        from coforobo_h2 import drives

        from coforobo.env.bare import BareStation
        from experiments.probes.cycle_labels import align
        key,data,bins = loaded[0]
        model,_ = BareStation.draw(key).build()
        drives.apply(model)
        if 'motor_goal' not in data:
            data['motor_goal'] = align(model,data)
        bank = Bank(env,data,bins,None)
        bank.y = unshape(bank.y,cfg.hand_deadband,cfg.hand_label_tol)
        out['bank_keys'] = sorted(bank.data)
        out['rows'] = len(bank.y)
        starts = Starts(env,bank)
        out['park_keys'] = sorted(starts.park)
        net = Policy().cuda()
        if cfg.init:
            net.load_state_dict(torch.load(cfg.init,map_location='cuda:0',weights_only=False)['net'])
        elif not all(m.startswith(('track_','field_')) for m in modes):
            with torch.enable_grad():
                out['bc_mse'] = clone(net,bank,cfg)
        counts = np.full(len(STRATA),env.n//len(STRATA))
        counts[0] += env.n-counts.sum()
        if any(m.startswith('field_') for m in modes):
            for k,(key_,data_,_) in enumerate(loaded):
                if 'motor_goal' not in data_:
                    model_,_ = BareStation.draw(key_).build()
                    drives.apply(model_)
                    data_['motor_goal'] = align(model_,data_)
            with torch.enable_grad():
                field = fit_field(loaded,env.amo,env.dev)
            for mode in [m for m in modes if m.startswith('field_')]:
                level,rand = dict(field_clean=(0.,0.),field_physics=(0.,1.),field_full=(1.,1.))[mode]
                torch.manual_seed(EVAL_SEED)
                c = np.zeros(len(STRATA),dtype=int)
                c[0] = env.n
                s,strata = starts.sample(c)
                env.reset_mixed(s,strata==0,level,rand)
                drive = FieldDriver(field,env,cfg)
                first = torch.full((env.n,),-1.,device=env.dev)
                for t in range(330):
                    env.step2(drive())
                    first = torch.where((first<0)&env.latched[:,EVENTS.index('picked')],t/30.,first)
                env.check()
                got = first[first>=0]
                out[mode] = dict(alive=float((~env.bad).float().mean()),
                                 rates=dict(zip(EVENTS,np.round(env.latched.float().mean(0).cpu().numpy(),4).tolist(),
                                                strict=True)),
                                 picked_at_median=float(got.median()) if len(got) else None,
                                 causes=dict(zip(CAUSES,torch.bincount(env.cause,minlength=len(CAUSES)).tolist(),
                                                 strict=True)))
                print('FIELD',mode,json.dumps(out[mode]),flush=True)
            modes = tuple(m for m in modes if not m.startswith('field_'))
        for mode in [m for m in modes if m.startswith('track_')]:
            # Scripted tracker alone (no policy) from parking for eval_steps decisions.
            level,rand = (1.,1.) if mode.startswith('track_full') else dict(track_clean=(0.,0.),track_physics=(0.,1.),
                                                                            track_cycle=(0.,0.),track_cycle_physics=(0.,1.),
                                                                            track_cycle_full=(1.,1.)).get(mode,(0.,0.))
            # Exploration-noise sensitivity: N(0, 0.01) on all action dims or on one group.
            group = dict(track_full_noise=(0,36),track_full_pink=(0,36),track_full_pink_body=(14,36),
                         track_full_red_body=(14,36),track_full_noise_hands=(0,14),track_full_noise_arms=(14,28),
                         track_full_noise_stance=(28,36)).get(mode)
            keep = torch.zeros(36,device=env.dev)
            if group:
                keep[group[0]:group[1]] = .01
            env.set_tracker(tracker_reference(model,data,env.amo.cpu().numpy(),cfg.tracker_rows,cfg.tracker_fade,cfg.tracker_freeze_right,cfg.tracker_fadein_rows,cfg.tracker_limit_weight),
                            mode!='track_full_noret')
            if cfg.tracker_servo_from>0 and cfg.tracker_servo_ref=='nominal':
                print('NOMINAL',env.record_nominal(starts),flush=True)
            torch.manual_seed(EVAL_SEED)
            c = np.zeros(len(STRATA),dtype=int)
            c[0] = env.n
            s,strata = starts.sample(c)
            env.reset_mixed(s,strata==0,level,rand)
            if mode.startswith('track_distill'):
                lv = 1. if mode.endswith('_full') else 0.
                fn = distill_gru if 'gru' in mode else distill
                out[mode] = fn(env,starts,cfg,lv,lv,Path('/runs/distill')/f'{cfg.distill_label or mode}.pt',cfg.distill_label or mode)
                continue
            T = cfg.eval_steps
            # Episode layout of each world relative to the demonstrator (basket shift, yaw) and the station.
            lay_shift,lay_R = env.t_layout[0].clone(),env.t_layout[1].clone()
            lay_yaw = torch.rad2deg(torch.atan2(lay_R[:,1,0],lay_R[:,0,0]))
            first = torch.full((env.n,len(EVENTS)),-1.,device=env.dev)
            died = torch.full((env.n,),-1.,device=env.dev)
            sdied = died.clone()
            if cfg.audit_every>1:
                env.budget.fill_(1e9)
            alive_at = {}
            fields = ('pad','travel','grip_min','support','mat','mat7','l9_11','peak','base_z','chute','tilt_deg',
                      'height','foreign','bed_bad','bed_lost','picked','pressed','dose','stable','returned',
                      'base_dxy','base_dyaw_deg','pushed')
            base0 = env.w.qpos[:,:7].clone()
            snap = torch.zeros(env.n,len(fields),device=env.dev)
            beta = 1. if 'pink' in mode else 2. if 'red' in mode else 0.
            eps = colored(T,env.n,36,beta,env.dev)
            from collections import Counter
            pairs_seen = Counter()
            servo_trace = []
            stage_trace = []
            grasp_v = grasp_R = serr = None
            for t in range(T):
                env.step2(keep*eps[t])
                if t==200:
                    # Basket in the left hand-mount frame after the lift: the grasp each world ended up with.
                    R_h = matrix(env.quat[:,env.left].double()).float()
                    grasp_v = torch.einsum('nji,nj->ni',R_h,env.pose[:,:3]-env.xyz[:,env.left])
                    grasp_R = R_h.transpose(1,2)@matrix(env.pose[:,3:7].double()).float()
                if cfg.tracker_servo_until>0 and t==cfg.tracker_servo_until-1 and '_err' in env.t_ref:
                    serr = env.t_ref['_err'][0].clone()
                first = torch.where((first<0)&env.latched,t/30.,first)
                sdied = torch.where((sdied<0)&env.strict_bad,t/30.,sdied)
                now = (died<0)&env.bad
                died = torch.where(now,t/30.,died)
                if (now&(env.cause==CAUSES.index('contact'))).any():
                    for k_,v_ in foreign_pairs(env,now&(env.cause==CAUSES.index('contact'))):
                        pairs_seen[k_] += v_
                if t%15==14 and '_err' in env.t_ref and (~env.bad).any():
                    al = ~env.bad
                    servo_trace.append([round((t+1)/30,1)]+[round(float(e[al].median()),4) for e in env.t_ref['_err']])
                if t%15==14 and (~env.bad).any():
                    al = ~env.bad
                    L_ = env.contacts.loads[al]
                    row = int(env.t_k[al].median().clamp_max(len(data['qpos'])-1))
                    demo_z = float(np.asarray(data['qpos'][row])[-12])
                    stage_trace.append(dict(t=round((t+1)/30,1),alive=round(float(al.float().mean()),3),row=row,
                        support=round(float(L_[:,3:5].sum(1).median()),2),grip=round(float(L_[:,:3].amin(1).median()),2),
                        pad=round(float(L_[:,5].median()),2),chute=round(float((env.pose[al,:3]-env.chute).norm(dim=1).median()),4),
                        dz_demo=round(float(env.pose[al,2].median())-demo_z,4),
                        seat_dz=round(float(env.t_dz[al,0].median()),4),grip_g=round(float(env.t_g[al].median()),3),
                        right_knob=round(float(L_[:,9:13].sum(1).median()),2),bed=round(float(L_[:,13:20].sum(1).median()),2)))
                if now.any():
                    L = env.contacts.loads
                    st = env.status
                    tilt = torch.rad2deg(torch.acos((1-2*(env.pose[:,4:6]**2).sum(1)).clamp(-1,1)))
                    v = torch.stack((L[:,5],env.w.qpos[:,env.station.travel],L[:,:3].amin(1),L[:,3:5].sum(1),
                                     L[:,6]+L[:,7],L[:,7],L[:,9:12].sum(1),env.peak,env.w.qpos[:,2],
                                     (env.pose[:,:3]-env.chute).norm(dim=1),tilt,env.pose[:,2]-env.ref[:,2],L[:,20],
                                     env.bed.bad.float(),env.bed.lost.float(),st[:,0].float(),st[:,1].float(),
                                     st[:,2].float(),st[:,3].float(),st[:,4].float(),
                                     (env.w.qpos[:,:2]-base0[:,:2]).norm(dim=1),
                                     torch.rad2deg(rotvec(matrix(env.w.qpos[:,3:7].double()).float()
                                                          @matrix(base0[:,3:7].double()).float().transpose(1,2))[:,2]).abs(),
                                     (env.push.norm(dim=1)>0).float()),1)
                    snap = torch.where(now[:,None],v,snap)
                if (t+1)%150==0:
                    alive_at[(t+1)//30] = round(float((~env.bad).float().mean()),4)
            env.check()
            ok = ~env.bad
            when = {}
            for i,name in enumerate(EVENTS):
                got = first[:,i][first[:,i]>=0]
                if len(got):
                    when[name] = round(float(got.median()),2)
            d = died[died>=0]
            cause_time = {}
            for i,name in enumerate(CAUSES):
                m = (env.cause==i)&(died>=0)
                if m.any():
                    cause_time[name] = [round(float(q),2) for q in torch.quantile(died[m],torch.tensor([.1,.5,.9],device=env.dev))]
            chute = (env.pose[:,:3]-env.chute).norm(dim=1)
            at_death = {}
            for i,name in enumerate(CAUSES):
                m = (env.cause==i)&(died>=0)
                if m.any():
                    at_death[name] = dict(zip(fields,[round(float(x),4) for x in snap[m].median(0).values],strict=True))
            al = ~env.bad
            out[mode+'_alive_base'] = dict(dxy=[round(float(q),4) for q in torch.quantile((env.w.qpos[:,:2]-base0[:,:2]).norm(dim=1)[al],torch.tensor([.5,.9,.99],device=env.dev))] if al.any() else None,
                                           pushed=round(float((env.push.norm(dim=1)>0).float()[al].mean()),3) if al.any() else None)
            print('BASE',mode,json.dumps(out[mode+'_alive_base']),flush=True)
            # Outcomes by layout: basket dx, dy (cm, 3 bins each) and yaw (3 bins).
            seated_ = env.latched[:,EVENTS.index('seated')]
            picked_ = env.latched[:,EVENTS.index('picked')]
            bx = torch.bucketize(lay_shift[:,0],torch.tensor([-.01,.01],device=env.dev))
            by_ = torch.bucketize(lay_shift[:,1],torch.tensor([-.01,.01],device=env.dev))
            bz = torch.bucketize(lay_yaw,torch.tensor([-4.,4.],device=env.dev))
            by_layout = {}
            for i_ in range(3):
                for j_ in range(3):
                    for l_ in range(3):
                        mm = (bx==i_)&(by_==j_)&(bz==l_)
                        if mm.sum()<5:
                            continue
                        by_layout[f'x{"-0+"[i_]} y{"-0+"[j_]} yaw{"-0+"[l_]}'] = dict(
                            n=int(mm.sum()),picked=round(float(picked_[mm].float().mean()),2),
                            seated=round(float(seated_[mm].float().mean()),2),alive=round(float(ok[mm].float().mean()),2),
                            contact=round(float((env.cause[mm]==CAUSES.index('contact')).float().mean()),2),
                            grip_lost=round(float((env.cause[mm]==CAUSES.index('grip_lost')).float().mean()),2))
            # Outcomes by tercile of the grasp deviation (from the world nearest the demonstrator layout)
            # and of the servo position error when the servo freezes.
            by_factor = {}
            def terciles(name,x):
                q_ = torch.quantile(x,torch.tensor([1/3,2/3],device=env.dev))
                b_ = torch.bucketize(x,q_)
                by_factor[name] = [dict(upto=round(float(q_[i_]),4) if i_<2 else round(float(x.max()),4),
                                        seated=round(float(seated_[b_==i_].float().mean()),3),
                                        alive=round(float(ok[b_==i_].float().mean()),3),
                                        grip_lost=round(float((env.cause[b_==i_]==CAUSES.index('grip_lost')).float().mean()),3))
                                   for i_ in range(3)]
            if grasp_v is not None:
                c0 = int((lay_shift.norm(dim=1)+torch.deg2rad(lay_yaw.abs())*.1).argmin())
                terciles('grasp_pos',(grasp_v-grasp_v[c0]).norm(dim=1))
                terciles('grasp_rot_deg',torch.rad2deg(rotvec(grasp_R@grasp_R[c0].T.expand_as(grasp_R)).norm(dim=1)))
            if serr is not None:
                terciles('servo_err_at_freeze',serr)
            out[mode] = dict(at_death=at_death,foreign=pairs_seen.most_common(10),servo_trace=servo_trace,stage_trace=stage_trace,by_layout=by_layout,by_factor=by_factor,alive=float(ok.float().mean()),alive_at=alive_at,
                             strict_alive=float((~env.strict_bad).float().mean()),
                             strict_died_quantiles=[round(float(q),2) for q in torch.quantile(sdied[sdied>=0],torch.tensor([.1,.5,.9],device=env.dev))] if (sdied>=0).any() else None,
                             audit_every=cfg.audit_every,
                             rates=dict(zip(EVENTS,np.round(env.latched.float().mean(0).cpu().numpy(),4).tolist(),strict=True)),
                             median_s=when,died_quantiles=cause_time,
                             chute_dist_alive=[round(float(q),4) for q in torch.quantile(chute[ok],torch.tensor([.1,.5,.9],device=env.dev))] if ok.any() else None,
                             lift_alive=round(float((env.pose[:,2]-env.ref[:,2])[ok].median()),4) if ok.any() else None,
                             causes=dict(zip(CAUSES,torch.bincount(env.cause,minlength=len(CAUSES)).tolist(),strict=True)))
            print('TRACK',mode,json.dumps(out[mode]),flush=True)
        if any(m.startswith('track_') for m in modes):
            env.t_ref = None
            modes = tuple(m for m in modes if not m.startswith('track_'))
        if cfg.pregrasp_gain>0:
            out['grasp_offset'] = env.set_grasp(bank)
        if 'fingers' in modes:
            out['fingers'] = finger_goals(env,starts,bank,net)
            print('FINGERS',json.dumps(out['fingers']),flush=True)
        if 'geometry' in modes:
            out['geometry'] = geometry(env,bank)
            print('GEOMETRY',json.dumps(out['geometry']),flush=True)
        for mode in [m for m in modes if m.startswith('trace_')]:
            out[mode] = trace(env,starts,net,level=0. if mode=='trace_nominal' else 1.)
            print('TRACE',mode,json.dumps(out[mode]),flush=True)
        modes = tuple(m for m in modes if m not in ('geometry','fingers') and not m.startswith('trace_'))
        for mode in [m for m in modes if m.startswith('park_')]:
            # From parking for 11 s, deterministic BC: clean (no randomization), physics-only
            # randomization (nominal tools), and full eval-style randomization.
            level,rand = dict(park_clean=(0.,0.),park_physics=(0.,1.),park_full=(1.,1.))[mode]
            torch.manual_seed(seed)
            c = np.zeros(len(STRATA),dtype=int)
            c[0] = env.n
            s,strata = starts.sample(c)
            x = env.reset_mixed(s,strata==0,level,rand)
            for _ in range(330):
                x,_,_,_ = env.step2(net(x)[0])
            env.check()
            out[mode] = dict(alive=float((~env.bad).float().mean()),
                             rates=dict(zip(EVENTS,np.round(env.latched.float().mean(0).cpu().numpy(),4).tolist(),
                                            strict=True)),
                             causes=dict(zip(CAUSES,torch.bincount(env.cause,minlength=len(CAUSES)).tolist(),strict=True)))
            print('PARK',mode,json.dumps(out[mode]),flush=True)
        modes = tuple(m for m in modes if not m.startswith('park_'))
        if 'pairs' in modes:
            out['pairs'] = pairs(env,starts,net,cfg)
            print('PAIRS',json.dumps(out['pairs']),flush=True)
            modes = tuple(m for m in modes if m!='pairs')
        for mode in modes:
            torch.manual_seed(seed)
            s,strata = starts.sample(counts)
            rows = starts.rows.clone()
            rand = 1. if mode in ('hold_rand','noise_rand') else 0.
            x = env.reset_mixed(s,strata==0,rand,rand)
            if mode=='hold_nopush':
                env.push.zero_()
                env.delay.zero_()
            # Contacts at the reset itself (before any tick): loads are restored from the bank.
            first = torch.full((env.n,),steps,device=env.dev)
            fingers = []
            for t in range(steps):
                if mode.startswith('hold'):
                    a = torch.zeros(env.n,36,device=env.dev)
                elif mode.startswith('noise'):
                    a = .03*torch.randn(env.n,36,device=env.dev)
                    part = dict(noise_hands=(0,14),noise_arms=(14,28),noise_stance=(28,36),
                                noise_left=(0,7)).get(mode)
                    if part:
                        keep = torch.zeros(36,device=env.dev)
                        keep[part[0]:part[1]] = 1
                        a = a*keep
                    if mode=='noise_small':
                        a = a*.1
                elif mode=='replay':
                    a = torch.zeros(env.n,36,device=env.dev)
                    ids = (rows+t).clamp(0,len(bank.y)-1)
                    a[:,:28] = torch.where((rows>=0)[:,None],bank.y[ids],0.)
                else:
                    a = net(x)[0]
                x,_,done,_ = env.step2(a)
                first = torch.where(done&(first==steps),t,first)
                fingers.append(env.contacts.loads[:,:3].clone())
            env.check()
            res = {}
            cause = env.cause.cpu().numpy()
            out['not_restored'] = starts.missing
            st = strata.cpu().numpy()
            fi = first.cpu().numpy()
            for i,name in enumerate(STRATA):
                mask = st==i
                c = np.bincount(cause[mask],minlength=len(CAUSES))
                f0 = fingers[0][torch.as_tensor(mask,device=env.dev)]
                res[name] = dict(n=int(mask.sum()),finger_N_step0=np.round(f0.median(0).values.cpu().numpy(),2).tolist(),alive=round(float((~env.bad).cpu().numpy()[mask].mean()),3),
                                 first_fail_median=float(np.median(fi[mask])),
                                 causes={k:int(v) for k,v in zip(CAUSES,c,strict=True) if v and k!='alive'})
            out[mode] = res
            print('PROBE',mode,json.dumps(res),flush=True)
    return out
