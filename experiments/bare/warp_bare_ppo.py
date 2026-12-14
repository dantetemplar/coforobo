"""Local MJLab Simulation / MuJoCo-Warp port of the bare fork PPO task.

This is not a registered full WBC task. Use CPU worlds in the isolated WBC
venv. Only the empty airborne-to-fork part before dosing is supported. A
native integration snapshot is an initial condition, never a correction.
"""
import argparse
import copy
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation,check_model
from experiments.bare.bare_ppo import Agent,batch,privileged,reward,update
from experiments.bare.bare_ppo_env import history
from experiments.bare.bare_ppo_reset import STATE,start,restore,frozen_query
from experiments.bare.bare_residual import PERIOD,LIMIT,features,blend,VERSION,readings
from experiments.common.cell_teacher import save
from experiments.common.dex3 import Dex3Skin
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load
from experiments.bare.train_bare_ppo import write


def simulation(model,count):
    from mjlab.sim.sim import Simulation,SimulationCfg,MujocoCfg
    if model.opt.cone!=mj.mjtCone.mjCONE_ELLIPTIC or model.opt.integrator!=mj.mjtIntegrator.mjINT_IMPLICITFAST:
        raise ValueError('Different contact solver')
    options = MujocoCfg(timestep=.001,impratio=100.,cone='elliptic',iterations=60,ccd_iterations=35)
    sim = Simulation(count,SimulationCfg(mujoco=options,nconmax=160,njmax=2048),model,device='cpu')
    check_model(sim.mj_model)
    return sim


def loads(c,sim):
    """Elliptic cones: first row of each live world's constraint is normal force."""
    d = sim.wp_data
    contact = d.contact
    count = int(d.nacon.numpy()[0])
    geoms,addr = contact.geom.numpy(),contact.efc_address.numpy()
    if not 0<=count<=len(geoms):
        raise ValueError('Contact buffer overflow')
    forces = d.efc.force.numpy()
    ids = contact.worldid.numpy()
    pos,frame = contact.pos.numpy(),contact.frame.numpy()
    xpos,xmat = d.xpos.numpy(),d.xmat.numpy()
    grip = np.zeros((d.nworld,3))
    pads = np.zeros((d.nworld,2))
    touch = np.zeros((d.nworld,2,33))
    invalid = [None]*d.nworld
    second = c.model.geom('fork_b').id
    for k in range(count):
        j = int(ids[k])
        ix = int(addr[k,0])
        if ix<0:
            continue
        if not 0<=j<d.nworld or ix>=forces.shape[1]:
            raise ValueError('Unexpected world or constraint address')
        normal = float(forces[j,ix])
        a,b = geoms[k]
        bodies = set(c.model.geom_bodyid[[a,b]])
        c.skin.project(touch[j],geoms[k],pos[k],frame[k,0],normal,xpos[j],xmat[j])
        if (a in c.ground or b in c.ground) and c.feet & bodies:
            continue
        names = {c.names[a],c.names[b]}
        if c.base_id in (a,b) and (a in c.rails or b in c.rails):
            pads[j,int(second in (a,b))] += normal
        elif 'handle' in names and c.digits.keys() & bodies:
            finger, = c.digits.keys() & bodies
            grip[j,c.digits[finger]] += normal
        elif names!={'mat','tamper_base'}:
            invalid[j] = 'Unexpected contact: '+str(sorted(names))
    return grip,pads,Dex3Skin.readout(touch),invalid


def restore_worlds(sim,c,state,count):
    restore(c,state)
    sim.reset()
    for key in ('qpos','qvel','qacc_warmstart','ctrl'):
        getattr(sim.data,key)[:] = torch.as_tensor(getattr(c.data,key))
    sim.forward()
    if not torch.isfinite(sim.data.sensordata).all():
        raise ValueError('Invalid initial telemetry')
    ctrs = []
    for _ in range(count):
        ctr = copy.deepcopy(c.controller)
        ctr.fusion.read = lambda f=ctr.fusion:f.packet.touch
        ctrs.append(ctr)
    return ctrs,[copy.deepcopy(c.bus) for _ in range(count)]


def critic_input(c,q,grip,pads):
    # Scratch critic container only. Never assign to either solver's state.
    from types import SimpleNamespace
    trace = dict(grip_n=[grip],fork_pads_n=[pads],base_n=[0.])
    return privileged(SimpleNamespace(data=SimpleNamespace(qpos=q),model=c.model,level_z=c.level_z,trace=trace))


@torch.no_grad()
def episode(sim,c,state,agent,forecast,training):
    count = sim.num_envs
    controllers,buses = restore_worlds(sim,c,state,count)
    signals = np.tile(history(state),(count,1,1))
    offsets = np.zeros((count,len(LIMIT)))
    previous = np.tile(state['prev'],(count,1))
    grip,pads,_,invalid = loads(c,sim)
    records = [[] for _ in range(count)]
    failure = [None]*count
    lo,hi = c.model.actuator_ctrlrange.T
    trace = []
    for block in np.split(forecast,len(forecast)//PERIOD):
        active = [j for j in range(count) if failure[j] is None]
        if not active:
            break
        poses = sim.data.qpos.numpy().copy()
        x = torch.from_numpy(np.stack([features(signals[j],block[0],offsets[j]) for j in active]))
        targets = torch.tensor(np.stack([critic_input(c,poses[j],grip[j],pads[j]) for j in active]),dtype=torch.float32)
        dist = agent.distribution(x)
        a = dist.sample() if training else dist.mean
        logp = dist.log_prob(a).sum(1)
        value = agent.value(x,targets)
        commands = {}
        for k,j in enumerate(active):
            commands[j],offsets[j] = blend(block,offsets[j],a[k].numpy().astype(float),c.model.actuator_ctrlrange,previous[j])
        start_index = len(trace)
        ended = {}
        for i in range(PERIOD):
            # MJWarp exposes the previous pre-integration sensors. Live, not
            # replayed torque/touch. Pose and controller clocks stay separate.
            sensors = sim.data.sensordata.numpy().copy()
            for j in active:
                if failure[j]:
                    continue
                command = commands[j][i]
                packet = buses[j].read(sensors[j])
                ctrl = controllers[j].command(packet,command,(command-previous[j])/.001)
                sim.data.ctrl[j] = torch.as_tensor(ctrl.clip(lo,hi),dtype=torch.float32)
                previous[j] = command
                signals[j,:-1] = signals[j,1:]
                signals[j,-1] = readings(packet)
            sim.step()
            grip,pads,touch,invalid = loads(c,sim)
            sensors = sim.data.sensordata.numpy()
            q = sim.data.qpos.numpy().copy()
            if not np.isfinite(q).all():
                raise FloatingPointError('Nonfinite Warp state')
            angle = np.degrees(np.arccos((1.-2.*np.square(q[:,57:59]).sum(1)).clip(-1.,1.)))
            trace.append((grip,pads,angle,q))
            for j in active:
                if failure[j]:
                    continue
                buses[j].latch(sensors[j],touch[j])
                if invalid[j] or grip[j].min()<=.5 or q[j,55]-c.floor_z<.095:
                    failure[j] = invalid[j] or 'Lost grip or height'
                    ended[j] = len(trace)
            if all(failure):
                break
        for k,j in enumerate(active):
            segment = trace[start_index:ended.get(j,len(trace))]
            g,p,angle = [np.stack([row[i][j] for row in segment]) for i in range(3)]
            score = reward(g,p,np.zeros(len(g)),angle,bool(failure[j]))
            records[j].append((x[k].numpy(),targets[k].numpy(),a[k].numpy(),logp[k].item(),value[k].item(),score))
    rows = [dict(world=j,steps=len(controllers[j].history),failure=failure[j],reward=sum(r[-1] for r in records[j]))
            for j in range(count)]
    arrays = {k:np.stack(v) for k,v in zip(('grip','pads','tilt','qpos'),zip(*trace,strict=True),strict=True)}
    return rows,[batch(r) for r in records],arrays


def run(root,base,dest,index,updates,worlds):
    torch.set_num_threads(1)
    torch.manual_seed(50451)
    folder = root/f'anchor{index}'
    info = load(folder/'index.json')
    plan = load(root/'plan.json')
    row, = [v for v in info['rows'] if v['query']==117]
    path = folder/'117.npz'
    if digest(path)!=row['sha256'] or info['seed']!=plan['train'][index] or info['seed'] in plan['held']:
        raise ValueError('Different training scene')
    with np.load(path) as data:
        state = dict(data)
    if state['dose'] or state['fill'] or not state['picked']:
        raise ValueError('Only empty fork approach supported')
    c = start(BareStation.draw(info['seed']))
    if len(state['state'])!=mj.mj_stateSize(c.model,STATE):
        raise ValueError('Incompatible integration layout')
    restore(c,state)
    with np.load(folder/'reference.npz') as data:
        for k in ('qpos','qvel'):
            np.testing.assert_array_equal(getattr(c.data,k),data['117_'+k][0])
    model,visual = base/'field5/actor.pt',base/'vision2/visual.npz'
    if digest(model)!=plan['actor'] or digest(visual)!=plan['visual']:
        raise ValueError('Changed frozen field')
    actor = Actor(model,visual,c.model.actuator_ctrlrange,gpu=False)
    dest.mkdir(exist_ok=False)
    sim = simulation(c.model,worlds)
    agent = Agent()
    initial = root/'ppo1/motor024.pt'
    if digest(initial)!=load(root/'ppo1/training_comparison.json')['final']:
        raise ValueError('Different native PPO export')
    agent.actor.load_state_dict(torch.load(initial,weights_only=True,map_location='cpu')['motor'])
    optimizer = torch.optim.Adam([dict(params=agent.actor.parameters(),lr=.00025),
              dict(params=[agent.log_std],lr=.00025),dict(params=agent.critic.parameters(),lr=.002)])
    save(dest/'config.json',dict(scope='MJLab Simulation, Warp CPU; local training only, one seed, no cycle',
          seed=info['seed'],worlds=worlds,updates=updates,initial=digest(initial),solver=mj.__version__,
          versions={k:version(k) for k in ('mjlab','wbc-mjlab','mujoco-warp','warp-lang')},reset=digest(path)))
    for i in range(updates+2):
        if (dest/'STOP').exists() or (root/'STOP').exists():
            return
        forecast = frozen_query(actor,state)
        training = 0<i<=updates
        rows,episodes,arrays = episode(sim,c,state,agent,forecast,training)
        if training and max(r['steps'] for r in rows)<PERIOD:
            raise ValueError('Cannot train from an immediately failed transfer')
        stats = update(agent,optimizer,episodes,epochs=3) if training else {}
        with (dest/f'physical{i}.npz').open('xb') as f:
            np.savez_compressed(f,**arrays,lengths=[len(e['obs']) for e in episodes],
                                **{k:np.concatenate([e[k] for e in episodes]) for k in episodes[0]})
        save(dest/f'iteration{i}.json',dict(training=training,rows=rows,stats=stats))
        print(i,rows,stats,flush=True)
        if training:
            write(dest/f'motor{i}.pt',dict(version=VERSION,motor=agent.actor.state_dict(),update=i,
                                          actor=plan['actor'],visual=plan['visual']))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','base','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--index',type=int,choices=range(8),default=0)
    p.add_argument('--updates',type=int,default=3)
    p.add_argument('--worlds',type=int,default=4)
    run(**vars(p.parse_args()))
