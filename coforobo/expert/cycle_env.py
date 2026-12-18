"""Free-base AMO-36 curriculum. No reference, clock or task flags in actor observations."""
from __future__ import annotations

import math

import mujoco_warp as mw
import torch
import warp as wp
from coforobo_h2 import drives
from coforobo_h2.proprio import actuator_map

from coforobo.control.dex3 import WarpSkin
from coforobo.env.bare import BareStation, check_model
from coforobo.expert.cycle_bed import CycleBed, matrix
from coforobo.expert.cycle_contacts import Contacts
from coforobo.expert.v5 import OBS, indices, observation, verify_runtime
from coforobo.expert.v5_scene import StationGeometry
from coforobo.physics import Worlds
from coforobo.policy.pickup_bc import park

INPUT = OBS+13+12+20
SKILLS = ('approach','grasp','carry','seat','button','dose','return','distribution','landing',
          'take_tamper','transfer','press','withdraw','park')
# Sampling strata in recorded reset banks, NOT in the policy, reward or execution.
CUTS = (3500,7300,11000,13500,16000,20000,28000,30500,36300,42000,46500,49000,54000)


def features(qpos,qvel,prev,touch,loads,coffee,station,pos,vel,sdk):
    pose = qpos[:,-14:]
    scene = station.features(pose,qpos[:,station.travel])
    o = observation(qpos[:,pos][:,sdk],qvel[:,vel][:,sdk],touch,prev,pose,scene,coffee)
    return torch.cat((o,qpos[:,:7],qvel[:,:6],qvel[:,-12:],loads[:,:20]),1)


def standing(q,v,a,home):
    """Local double-support controller. No forces on base or foot constraints.

    torques come only from the joint drives. Velocity commands move the stance
    within its support polygon; this is a countertop task, not a gait planner.
    """
    rot = matrix(q[:,3:7])
    roll = torch.atan2(rot[:,2,1],rot[:,2,2])
    pitch = torch.asin((-rot[:,2,0]).clamp(-1,1))
    yaw = torch.atan2(rot[:,1,0],rot[:,0,0])
    r,p,y,h,vx,vy,vyaw,pyaw = a.clamp(-1,1).unbind(1)
    # Desired roll/pitch/yaw are absolute torso attitude in the station frame.
    target = home.expand(len(q),-1).clone()
    target[:,12] = .25*y-yaw
    target[:,13] = .15*r-roll
    target[:,14] = .25*p-pitch
    crouch = ((home.new_tensor(1.04252)+.025*h-q[:,2])*(-3.)+.08*v[:,2]).clamp(-.04,.15)
    dx = (.04*vx-v[:,0])*.045
    dy = (.04*vy-v[:,1])*.045
    turn = (.12*pyaw-yaw)*.16+(.1*vyaw-v[:,5])*.015
    for k in (0,6):
        target[:,k] += -.5*crouch+dx
        target[:,k+1] += dy
        target[:,k+2] -= turn
        target[:,k+3] += crouch
        target[:,k+4] += .35*roll+.045*v[:,3]-dy
        target[:,k+5] += .45*pitch+.06*v[:,4]-.5*crouch-dx
    return target


class Cycle:
    def __init__(self,n,seed):
        self.runtime = verify_runtime()
        self.seed,self.n = seed,n
        self.domain = BareStation.draw(seed)
        m,bed = self.domain.build()
        check_model(m)
        if m.nq!=67 or m.opt.timestep!=.001 or self.domain.coffee!='hybrid-2':
            raise ValueError('Expected free H2 hybrid-2 1 kHz')
        self.m = m
        # Same joint-space gain compensation and motor torque saturation as
        # Servo.enable_teacher_feedforward; never apply a wrench to the base.
        kp0 = m.actuator_gainprm[:,0].copy()
        kd0 = -m.actuator_biasprm[:,2].copy()
        drives.apply(m)
        # Compile the union of possible pressure interfaces. The seven nodes
        # are recessed inside the basket until the corresponding bed rises.
        for k in range(7):
            m.geom(f'bed_{k}').contype[0] = 4
        self.w = w = Worlds(m,n,'cuda:0')
        sim = w.sim
        sim.expand_model_fields(('geom_size','body_mass','body_ipos','body_inertia','geom_friction'))
        sim.step_graph = None
        self.dev = w.qpos.device
        self.frict = wp.to_torch(sim.wp_model.geom_friction)
        self.frict0 = self.frict[0].clone()
        self.tamper = m.body('tamper').id
        self.tamper_mass = wp.to_torch(sim.wp_model.body_mass)[:,self.tamper]
        self.tamper_inertia = wp.to_torch(sim.wp_model.body_inertia)[:,self.tamper]
        self.mass0 = self.tamper_mass[0].clone()
        self.inertia0 = self.tamper_inertia[0].clone()
        self.skin = WarpSkin(sim,prefix='')
        self.contacts = Contacts(sim)
        self.bed = CycleBed(sim,bed)
        # Task tolerances (defaults: the v1/audit rules). A subclass may set self.tol before this
        # constructor; the values are baked into the captured CUDA graph.
        tol = {**dict(level_deg=3.,seat_m=.006,seat_z=0.,support=.25,quiet=.015,lost=.02),**getattr(self,'tol',{})}
        self.tol = tol
        self.bed.tilt_deg = tol['level_deg']
        self.station = StationGeometry(m,self.dev)
        self.xyz = wp.to_torch(sim.wp_data.xpos)
        self.quat = wp.to_torch(sim.wp_data.xquat)
        self.geom = wp.to_torch(sim.wp_data.geom_xpos)
        self.bias = wp.to_torch(sim.wp_data.qfrc_bias)
        self.warm = wp.to_torch(sim.wp_data.qacc_warmstart)
        self.basket = m.body('basket').id
        self.left = m.body('left_hand_mount').id
        self.right = m.body('right_hand_mount').id
        self.finger = m.geom('finger_pad').id
        self.handle = m.geom('handle').id
        self.knob = m.geom('tamper_knob').id
        self.mat_size = w.qpos.new_tensor(m.geom('mat').size[:2])
        self.level_z = float(m.geom('mat').pos[2]+m.geom('mat').size[2]+m.geom('basket_base').size[1]-m.geom('basket_base').pos[2])
        def ids(x):
            return torch.as_tensor(x,dtype=torch.long,device=self.dev)
        self.amo = ids(indices(m))
        self.arms = self.amo[14:]
        self.sdk = ids(actuator_map(m)).argsort()
        self.pos = ids(m.jnt_qposadr[m.actuator_trnid[:,0]])
        self.vel = ids(m.jnt_dofadr[m.actuator_trnid[:,0]])
        self.home = w.qpos.new_tensor(park(m))[self.pos]
        self.home[15] = .82
        self.lo,self.hi = w.qpos.new_tensor(m.actuator_ctrlrange.T).unbind()
        self.kp = w.qpos.new_tensor(m.actuator_gainprm[:,0])
        self.kp0,self.kd0 = w.qpos.new_tensor(kp0),w.qpos.new_tensor(kd0)
        self.force_lo,self.force_hi = w.qpos.new_tensor(m.actuator_forcerange.T).unbind()
        self.applied = wp.to_torch(sim.wp_data.qfrc_applied)
        self.kv = w.qpos.new_tensor(-m.actuator_biasprm[:,2])
        self.prev,self.inc = torch.empty_like(w.ctrl),torch.zeros_like(w.ctrl)
        self.invalid = torch.zeros((),device=self.dev,dtype=torch.bool)
        self.status = w.qpos.new_zeros(n,6)
        self.bad = torch.zeros(n,dtype=torch.bool,device=self.dev)
        # Shadow of the per-millisecond rules. With audit_every > 1 the sampled rules (grip, seating,
        # pressing without a seated basket, dose alignment) end a world only every audit_every ms,
        # like the 50 Hz Warp audit; strict_bad still records the first per-millisecond violation.
        self.strict_bad = self.bad.clone()
        self.audit_every = torch.ones((),dtype=torch.long,device=self.dev)
        self.tick_n = torch.zeros((),dtype=torch.long,device=self.dev)
        # Any non-whitelisted contact ends the episode (v1 rule). A subclass may clear
        # this before graph capture's replays to apply its own contact budget.
        self.fatal = torch.ones((),dtype=torch.bool,device=self.dev)
        self.touch = w.qpos.new_zeros(n,66)
        self.peak = w.qpos.new_zeros(n)
        self.pressed = self.bad.clone()
        self.released = self.bad.clone()
        self.ref = w.qpos.new_tensor(m.qpos0[-14:]).repeat(n,1)
        self.pose = w.qpos.new_zeros(n,7)
        self.chute = self.station.xyz[2]
        self.bed.t.depth.zero_()
        self.bed.h.zero_()
        self.bed.t.inputs.zero_()
        self.prev.copy_(self.home)
        self.speed = torch.zeros_like(self.prev)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
            with wp.ScopedCapture(external=True):
                self._tick()

    def _tick(self):
        w = self.w
        m,d = w.sim.wp_model,w.sim.wp_data
        self.bed.geometry()
        mw.step1(m,d)
        self.speed.lerp_(self.inc,.15)
        self.prev.add_(self.speed)
        ctrl = self.prev.clone()
        ctrl[:,17:] += (self.bias[:,self.vel[17:]]+1000*self.kv[17:]*self.speed[:,17:])/self.kp[17:]
        # Fast attitude feedback between the 30 Hz stance commands.
        pitch = .9*w.qpos[:,5]+.06*w.qvel[:,4]
        ctrl[:,5] += pitch
        ctrl[:,11] += pitch
        w.ctrl.copy_(ctrl.clamp(self.lo,self.hi))
        q,dq = w.qpos[:,self.pos],w.qvel[:,self.vel]
        speed = 1000*self.speed
        speed[:,:17] = 0.
        pd = (self.kp*(w.ctrl-q)-self.kv*dq).clamp(self.force_lo,self.force_hi)
        extra = (self.kp0-self.kp)*(self.prev-q)+(self.kd0-self.kv)*(speed-dq)
        self.applied[:,self.vel] = (pd+extra).clamp(self.force_lo,self.force_hi)-pd
        self.pose.copy_(w.qpos[:,-14:-7])
        travel = w.qpos[:,self.station.travel].clone()
        quiet = w.qvel.abs().amax(1)<self.tol['quiet']
        mw.step2(m,d)
        self.invalid.logical_or_((w.nacon[0]>d.naconmax)|(w.nefc>d.njmax).any()|w.overflow.any()
                                 |~torch.isfinite(w.qpos).all()|~torch.isfinite(w.qvel).all())
        self.contacts.read()
        loads = self.contacts.loads
        grip = loads[:,:3].amin(1)>.5
        support = loads[:,3:5].sum(1)
        pad = loads[:,5]
        mat = loads[:,6]+loads[:,7]
        pos = self.pose[:,:3]
        height = pos[:,2]-self.ref[:,2]
        level = 1-2*(self.pose[:,4:6]**2).sum(1)>=math.cos(math.radians(self.tol['level_deg']))
        picked = (self.status[:,0]>0)|(grip & (mat<.1) & level & (height>.110) & (support<.25))
        off = pos-self.chute
        if self.tol['seat_z']>0:
            # Placed under the chute: horizontal and vertical windows; fork support only if required.
            near = (off[:,:2].norm(dim=1)<self.tol['seat_m'])&(off[:,2].abs()<self.tol['seat_z'])
        else:
            near = off.norm(dim=1)<self.tol['seat_m']
        seated = picked & grip & level & near & (support>self.tol['support'])
        pressed = torch.where((travel>=.004)&(pad>.2),self.status[:,1]+1,0.)
        dose = (self.status[:,2]+((pressed>=80)|(self.status[:,2]>0))).clamp_max(3500.)
        centre = pos-self.station.xyz[3]
        steady = (centre[:,:2].abs()+.043<=self.mat_size).all(1)&(centre[:,2]>.09)&(centre[:,2]<.18)&level&quiet
        stable = torch.where((dose==3500)&steady&(support<.25),self.status[:,3]+1,0.)
        returned = (self.status[:,4]>0)|(stable>=1500)
        self.status[:,0].copy_(picked)
        self.status[:,1].copy_(pressed)
        self.status[:,2].copy_(dose)
        self.status[:,3].copy_(stable)
        self.status[:,4].copy_(returned)
        self.bed.compress(loads[:,13:20],self.contacts.depth)
        force = loads[:,13:20].sum(1)
        self.peak.copy_(torch.maximum(self.peak,force))
        self.pressed.logical_or_((force>50)&(loads[:,12]>.5*force)&(loads[:,6]>.5)&grip)
        self.released.logical_or_(self.pressed&(force<.5)&(w.qpos[:,-5]-self.ref[:,9]>.06))
        lost = picked & (~grip | (loads[:,7]>0) | torch.where(returned,pos[:,2]<self.level_z-.003,(mat>=.1)|(height<.095)))
        sampled = (lost | ((pad>.2)&~seated) | ((dose>0)&(~level|((dose<3500)&~seated)))
                   | ((loads[:,9:12].sum(1)>.5)&~returned))
        hard = (((loads[:,20]>0)&self.fatal) | (pad>6.) | (travel>.008) | (w.qpos[:,2]<.88)
                | (self.peak>=115.) | self.bed.bad)
        self.strict_bad.logical_or_(sampled|hard)
        self.tick_n.add_(1)
        self.bad.logical_or_(hard | (sampled & (self.tick_n%self.audit_every==0)))

    def reset(self,s,randomize,parking):
        w = self.w
        w.sim.reset()
        for out,k in ((w.qpos,'qpos'),(w.qvel,'qvel'),(self.warm,'warm'),(self.prev,'prev'),
                      (w.ctrl,'ctrl'),(self.status,'status'),(self.touch,'touch'),(self.contacts.loads[:,:20],'loads')):
            out.copy_(s[k])
        self.contacts.loads[:,20].zero_()
        self.bad.zero_()
        self.strict_bad.zero_()
        self.invalid.zero_()
        self.peak.zero_()
        self.bed.reset(s)
        self.pressed.copy_(self.bed.bound & (self.contacts.loads[:,13:20].sum(1)>50))
        self.released.copy_(self.bed.bound & (self.contacts.loads[:,13:20].sum(1)<.5))
        self.ref.copy_(w.qpos.new_tensor(self.m.qpos0[-14:]))
        # Bumpless transfer: the previous privileged wrist IK command is not
        # the nominal reference. Reconstruct the motor target from its last
        # control, current bias and measured velocity; never reset object poses.
        self.speed.zero_()
        self.applied.zero_()
        if not parking:
            w.sim.forward()
            ids = self.arms
            v = w.qvel[:,self.vel[ids]]
            eq = w.ctrl[:,ids]-(self.bias[:,self.vel[ids]]+self.kv[ids]*v)/self.kp[ids]
            # A mixed reset can also sample tick zero: no preceding ctrl exists.
            self.prev[:,ids] = torch.where(s['tick'][:,None]>0,eq.clamp(self.lo[ids],self.hi[ids]),self.prev[:,ids])
            self.speed[:,ids] = (v*.001).clamp(-.0039,.0039)
        noise = torch.rand(self.n,device=self.dev)
        strength = randomize*(noise>=.2).float()
        self.tamper_mass.copy_(self.mass0)
        self.tamper_inertia.copy_(self.inertia0)
        self.frict.copy_(self.frict0)
        self.frict[:,:,0] *= 1+strength[:,None]*torch.empty_like(self.frict[:,:,0]).uniform_(-.3,.3)
        if parking:
            # Rigid translation on the support plane, only before first contact.
            factor = 1+strength*torch.empty_like(strength).uniform_(-.15,.15)
            self.tamper_mass.mul_(factor)
            self.tamper_inertia.mul_(factor[:,None])
            for i in (-14,-7):
                w.qpos[:,i:i+2] += strength[:,None]*w.qpos.new_empty(self.n,2).uniform_(-.018,.018)
            self.ref.copy_(w.qpos[:,-14:])
            w.qpos[:,self.pos[17:]] += strength[:,None]*torch.randn_like(w.ctrl[:,17:])*.005
        self.push = w.qpos.new_zeros(self.n,3)
        self.push[:,:2] = w.qpos.new_empty(self.n,2).uniform_(-2.,2.)*strength[:,None]*(noise[:,None]>.7)
        self.push_at = torch.randint(0,20,(self.n,),device=self.dev)
        self.delay = (torch.rand(self.n,device=self.dev)<strength*.2)[:,None]
        self.last = w.qpos.new_zeros(self.n,36)
        self.count = 0
        self.ms = 0
        w.xfrc_applied.zero_()
        w.sim.forward()
        self.potential = self.progress()
        return self.observe()

    def observe(self):
        return features(self.w.qpos,self.w.qvel,self.prev,self.touch,self.contacts.loads,self.bed.features(),
                        self.station,self.pos,self.vel,self.sdk)

    def progress(self):
        # Physical events determine reward, never inputs. No reference tracking.
        loads = self.contacts.loads
        q = self.w.qpos[:,-14:]
        basket,tool = q[:,:3],q[:,7:10]
        reach = (self.xyz[:,self.left]-self.geom[:,self.handle]).norm(dim=1)
        holding = (loads[:,:3]/.5).clamp(0,1).mean(1)
        height = (basket[:,2]-self.ref[:,2]).clamp(0,.11)
        gap = (basket-self.chute).norm(dim=1)
        button = (self.geom[:,self.finger]-self.geom[:,self.m.geom('cap').id]).norm(dim=1)
        fork = (loads[:,3:5].sum(1)/.25).clamp(0,1)
        delivered = self.bed.stats[:,0]/18.
        back = (basket[:,:2]-self.station.xyz[3,:2]).norm(dim=1)
        right = (self.xyz[:,self.right]-self.geom[:,self.knob]).norm(dim=1)
        lifted = (tool[:,2]-self.ref[:,9]).clamp(0,.09)
        aligned = (tool[:,:2]-basket[:,:2]).norm(dim=1)
        down = (tool[:,2]-basket[:,2]).abs()
        home = (tool-self.ref[:,7:10]).norm(dim=1)
        picked,filled,returned = self.status[:,0]>0,self.status[:,2]>=3500,self.status[:,4]>0
        press = self.bed.bound
        tamp = self.pressed
        p = -12*reach+2*holding+30*height
        p = torch.where(picked,10-12*gap+2*fork-4*button+8*delivered,p)
        p = torch.where(filled,23-10*back+self.status[:,3].clamp(max=1500)/750,p)
        p = torch.where(returned,30-8*right+30*lifted-8*aligned-4*down+2*(loads[:,6]>.5),p)
        p = torch.where(press,36+4*self.peak.clamp(max=50)/50-15*aligned,p)
        p = torch.where(tamp,42+20*lifted-5*aligned,p)
        return torch.where(self.released,48-10*home+2*(loads[:,8]>.5)-.1*loads[:,9:13].sum(1).clamp(max=10),p)

    def step(self,a):
        w = self.w
        count = (33,34,33)[self.count%3]
        command = torch.where(self.delay,self.last,a)
        self.last.copy_(a)
        goal = self.prev.clone()
        goal[:,self.amo] += command[:,:28].clamp(-1,1)*.1
        stance = standing(w.qpos,w.qvel,command[:,28:],self.home[:17])
        goal[:,:17] = self.prev[:,:17]+(stance-self.prev[:,:17]).clamp(-.006,.006)
        self.inc.copy_(((goal.clamp(self.lo,self.hi)-self.prev)/count).clamp(-.0039,.0039))
        w.xfrc_applied[:,self.left,:3] = self.push*((self.count-self.push_at).abs()<=1)[:,None]
        was = self.bad.clone()
        self.peak.zero_()
        self.inc.masked_fill_(was[:,None],0.)
        for _ in range(count):
            self.graph.replay()
            self.ms += 1
            if self.ms%10==0:
                self.bed.advance(self.pose,self.chute,self.status[:,2],~self.bad)
                self.bad.logical_or_(self.bed.bad|(self.bed.lost>self.tol['lost']))
                self.strict_bad.logical_or_(self.bed.bad|(self.bed.lost>self.tol['lost']))
        self.count += 1
        self.touch.copy_(self.skin.tensor().flatten(1))
        now = self.progress()
        reward = now-self.potential-.002*command.square().mean(1)
        reward = torch.where(was,0.,torch.where(self.bad,-8.,reward))
        self.potential = now
        return self.observe(),reward,self.bad.clone()

    def check(self):
        if self.bed.invalid.any().item():
            raise FloatingPointError('Training material mass or range invariant failed')
        if self.invalid.item():
            raise RuntimeError('Invalid free-base simulation or Warp capacity overflow')
