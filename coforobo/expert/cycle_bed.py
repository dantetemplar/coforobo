"""Device resident hybrid-2 training bed: swept incoming packets and 812 columns.

Particles escaping the basket are charged to loss immediately; the training
world does not render their subsequent ballistic deposition on the counter.
Use the independent BareCell judge, not this approximation, for acceptance.
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp

from coforobo.env.bed import DX, FLOOR, POINTS, ZONE
from coforobo.env.press_cell import CENTRE, LIP, PATCH_AREA, R
from coforobo.env.warp_material import Transport, _compress


def matrix(q):
    w,x,y,z = q.unbind(1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),1).view(-1,3,3)


class CycleBed:
    def __init__(self,sim,bed):
        n = sim.num_envs
        self.n = n
        self.t = t = Transport('cuda:0',n)
        self.h = wp.to_torch(t.h)
        self.depth = wp.to_torch(t.depth)
        self.inputs = wp.to_torch(t.inputs)
        self.ids = self.h.new_tensor(ZONE,dtype=torch.long).expand(n,-1)
        self.points = self.h.new_tensor(POINTS)
        self.area = self.h.new_tensor(PATCH_AREA)
        self.cap = bed.capacity
        self.bias = self.h.new_tensor(bed.bias)
        self.hardness = bed.batch.hardness
        self.zero = self.h.new_zeros(n,7)
        self.initial = self.zero.clone()
        self.mass = self.zero.clone()
        self.bound = self.h.new_zeros(n,dtype=torch.bool)
        self.bad = self.bound.clone()
        self.invalid = self.bound.clone()
        self.lost = self.h.new_zeros(n)
        self.fill = self.h.new_zeros(n)
        self.gravity = self.h.new_tensor([0,0,-9.81])
        self.nozzle = self.h.new_tensor(bed.grains.nozzle)
        self.dt = torch.arange(5,device=self.h.device,dtype=torch.float64).view(1,5,1)*.002
        self.p = self.h.new_zeros(n,64,3)
        self.v = torch.zeros_like(self.p)
        self.weight = self.h.new_zeros(n,64)
        self.slot = 0
        self.last = self.h.new_zeros(n,3)
        self.rot = self.h.new_zeros(n,3,3)
        self.omega = self.last.clone()
        self.vel = self.last.clone()
        m = sim.mj_model
        b = m.body('basket')
        self.mass0 = b.mass.item()
        self.ipos0 = self.h.new_tensor(b.ipos)
        self.inertia0 = self.h.new_tensor(b.inertia)
        self.moment = self.h.new_tensor([.00031,.00031,.00042])
        self.body = b.id
        k = m.geom('bed_0').id
        self.patch = wp.to_torch(sim.wp_model.geom_size)[:,k:k+7,0]
        self.model = sim.wp_model
        self.stats = self.h.new_zeros(n,25,dtype=torch.float32)

    def reset(self,s):
        for k in ('h','depth','lost','last','vel','omega'):
            getattr(self,k).copy_(s[k])
        self.rot.copy_(s['rotation'])
        self.bound.copy_(s['status'][:,5].bool())
        self.fill.copy_(s['status'][:,2]/3500.)
        self.weight.zero_()
        self.p.zero_()
        self.v.zero_()
        self.bad.zero_()
        self.invalid.zero_()
        if 'packets' in s:
            packets = s['packets']
            self.p.copy_(packets[:,:,:3])
            self.v.copy_(packets[:,:,3:6])
            self.weight.copy_(packets[:,:,6])
            if (self.weight[:,20:]!=0).any():
                raise ValueError('Too many airborne packets at curriculum start')
        self.slot = 20
        self.exit_speed = torch.zeros_like(self.lost)
        self.refresh()
        self.geometry()

    def geometry(self):
        self.patch.copy_((self.initial+FLOOR-self.depth-CENTRE).clamp_min(.00001))

    def compress(self,load,penetration):
        active = load.amax(1)>0
        self.bad.logical_or_(active & ((self.fill<1)|(self.mass.amin(1)<=0)))
        self.bound.logical_or_(active)
        self.inputs[:,:7].copy_(self.initial)
        self.inputs[:,7:14].copy_(self.depth)
        self.inputs[:,14:21].copy_(load/self.area)
        self.inputs[:,21:28].copy_(penetration)
        self.inputs[:,28].fill_(self.hardness)
        t = self.t
        wp.launch(_compress,t.depth.shape,inputs=[t.h,t.inputs,t.cells,t.count,t.depth])
        self.bad.logical_or_((self.bound & (self.depth>=.65*self.initial).any(1))|~self.depth.isfinite().all(1))

    def refresh(self):
        self.initial.copy_(self.zero.scatter_reduce(1,self.ids,self.h,'amax'))
        self.mass.copy_(self.zero.scatter_add(1,self.ids,self.h)*(.018/self.cap))
        total = self.h.sum(1,keepdim=True)
        mass = .018*total/self.cap
        surface = FLOOR+torch.minimum(self.h,(self.initial-self.depth).gather(1,self.ids))
        com = torch.cat((self.h@self.points,((FLOOR+surface)*self.h).sum(1,keepdim=True)*.5),1)/total.clamp_min(1e-12)
        delta = com-self.ipos0
        frac = mass/(mass+self.mass0)
        wp.to_torch(self.model.body_mass)[:,self.body].copy_((mass+self.mass0).flatten())
        wp.to_torch(self.model.body_ipos)[:,self.body].copy_(self.ipos0+delta*frac)
        inertia = self.inertia0+mass*self.moment+self.mass0*frac*(delta.square().sum(1,keepdim=True)-delta.square())
        wp.to_torch(self.model.body_inertia)[:,self.body].copy_(inertia)
        self.stats[:,0].copy_(1000*mass.flatten())
        self.stats[:,1:8].copy_(1000*self.mass)
        self.stats[:,22].copy_(18*self.lost)
        self.stats[:,23].copy_(18*self.weight.sum(1))
        self.stats[:,24].copy_(18*self.fill)
        error = (total.flatten()/self.cap+self.lost+self.weight.sum(1)-self.fill).abs()
        self.invalid.logical_or_((error>1e-6)|~error.isfinite()|(self.initial.amax(1)+FLOOR-CENTRE>.04))

    def features(self):
        self.stats[:,8:15].copy_(self.depth/self.initial.clamp_min(1e-9))
        self.stats[:,15:22].copy_(1000*(self.initial-self.depth))
        return self.stats

    def advance(self,pose,chute,dose,live):
        # Called at 100 Hz. No host step per world, no duration or phase input.
        pos = pose[:,:3].double()
        rot = matrix(pose[:,3:7].double())
        vel = (pos-self.last)*100
        acc = (vel-self.vel)*100
        skew = rot@self.rot.transpose(1,2)
        omega = (skew-skew.transpose(1,2))[:,[2,0,1],[1,2,0]]*50
        g = ((self.gravity-acc).unsqueeze(1)@rot).squeeze(1)
        w = (omega.unsqueeze(1)@rot).squeeze(1)
        dw = ((omega-self.omega).unsqueeze(1)@rot).squeeze(1)*100
        self.flight(pos,rot,chute,dose,live)
        # Fail invalid tilt before continuing. Live loaded runs must remain
        # within 3 degrees, where the original avalanche law uses four passes.
        self.bad.logical_or_(live & (self.fill>0) & (rot[:,2,2]<np.cos(np.deg2rad(getattr(self,'tilt_deg',3.)))))
        normal = (-g[:,2:3]).clamp_min(2.)
        xy = w[:,:2]
        angular = self.points[None]*w.square().sum(1)[:,None,None]-(xy@self.points.T)[:,:,None]*xy[:,None]
        angular += dw[:,2,None,None]*torch.stack((self.points[:,1],-self.points[:,0]),1)
        agitation = acc[:,:2].norm(dim=1)+angular.abs().amax((1,2))
        slope = .46-.42*((agitation-.28)/.8).clamp(0,1)
        p = wp.to_torch(self.t.params)
        p[:,:2].copy_(g[:,:2]/normal)
        p[:,2:3].copy_(.5/normal)
        p[:,3].copy_(DX*slope)
        p[:,4].fill_(FLOOR)
        p[:,5].fill_(LIP)
        wp.to_torch(self.t.angular).copy_(angular)
        old = self.h.clone()
        self.t.escaped.zero_()
        self.t.total.zero_()
        if self.t.graph is None:
            raise RuntimeError('No Warp transport graph')
        wp.capture_launch(self.t.graph)
        moving = live & ~self.bound
        self.h.copy_(torch.where(moving[:,None],self.h,old))
        self.lost.add_(torch.where(moving,wp.to_torch(self.t.escaped).sum(1)/self.cap,0.))
        self.exit_speed = torch.where(g[:,2]>0,self.exit_speed,.0)
        dz = .01*self.exit_speed+.00005*g[:,2]
        self.exit_speed.add_(.01*g[:,2].clamp_min(0))
        escaped = torch.minimum(self.h,dz.clamp_min(0)[:,None])*moving[:,None]
        self.h.sub_(escaped)
        self.lost.add_(escaped.sum(1)/self.cap)
        self.last.copy_(pos)
        self.rot.copy_(rot)
        self.omega.copy_(omega)
        self.vel.copy_(vel)
        self.refresh()

    def flight(self,pos,rot,chute,dose,live):
        # Swept intersection in the moving basket frame. At most five packets
        # per material tick. Never overwrite an airborne packet silently.
        slot = slice(self.slot,self.slot+5)
        self.slot = (self.slot+5)%60
        amount = (dose.double()/3500-self.fill).clamp_min(0)*live
        self.bad.logical_or_(live & (self.weight[:,slot].sum(1)>0))
        self.fill.add_(amount)
        self.lost.add_(self.weight[:,slot].sum(1))
        self.weight[:,slot] = amount[:,None]/5
        speed = torch.randn_like(self.v[:,slot])*.055
        speed[:,:,2] -= .68
        self.v[:,slot] = speed-self.gravity*self.dt
        self.p[:,slot] = chute.double().reshape(-1,1,3)+self.nozzle-speed*self.dt+.5*self.gravity*self.dt.square()
        self.p[:,slot,:2] += torch.empty_like(speed[:,:,:2]).uniform_(-.0025,.0025)
        before = (self.p-self.last[:,None])@self.rot
        self.p.add_(self.v*.01+self.gravity*.00005)
        self.v.add_(.01*self.gravity)
        after = (self.p-pos[:,None])@rot
        dz = before[:,:,2]-after[:,:,2]
        level = (self.initial.amax(1,keepdim=True)+FLOOR).clamp_min(LIP)
        fraction = ((before[:,:,2]-level)/dz.clamp_min(1e-12)).clamp(0,1)
        hit = before[:,:,:2]+(after[:,:,:2]-before[:,:,:2])*fraction[:,:,None]
        crossed = (before[:,:,2]>=LIP)&(after[:,:,2]<=level)&(dz>0)
        caught = crossed & (hit.square().sum(2)<R*R) & ~self.bound[:,None]
        captured = self.weight*caught
        total = captured.sum(1,keepdim=True)
        mean = (hit*captured[:,:,None]).sum(1)/total.clamp_min(1e-12)+self.bias
        profile = torch.exp(-((self.points[None]-mean[:,None])**2).sum(2)/(2*.026**2))
        self.h.add_(profile*total*self.cap/profile.sum(1,keepdim=True).clamp_min(1e-18))
        self.weight.masked_fill_(caught,0.)
        missed = (after[:,:,2]<LIP)|(self.p[:,:,2]<1.035)
        self.lost.add_((self.weight*missed).sum(1))
        self.weight.masked_fill_(missed,0.)
