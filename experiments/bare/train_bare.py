"""Continuous pickup and grinding BC for the inclined free portafilter.

Training-only kinematic labels, synthetic sensor augmentations from three
historical training traces, optional DAgger histories. Never export examples,
timestamps or a stage selector. Evaluation is a prefix, not a whole cycle.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.stable.machine_train import BOUNDARY,augment
from experiments.stable.stable_fit import observations
from experiments.stable.stable_net import Field,Machine,STRIDE,LAGS
from experiments.common.stable_review import load
from experiments.stable.train_stable import angular,histories


def training_data(root,labels):
    y,latent,_,n = observations(root,root/'visual1')
    with np.load(root/'visual1/supervision.npz') as data:
        seeds = data['seeds']
    start = 0
    plans = []
    for i in range(5):
        part = labels/f'shard{i}'
        info = load(part/'fit.json')
        if (info['source']!=digest(root/f'shard{i}/examples.npz') or info['index']!=i or
                info['mm'][-1]>.05 or info['deg'][-1]>.05 or info['limit_error']>0. or
                info['slew_mrad_per_ms']>4.):
            raise ValueError(f'Unsupported offline labels: {part}')
        plans.append(tuple(info.get(k,0.) for k in ('incline','yaw','raise_mm','side','down','margin')))
        with np.load(part/'labels.npz') as data:
            end = start+len(data['seeds'])
            np.testing.assert_array_equal(seeds[start:end],data['seeds'])
            y[start:end,:,:7] = data['left']
            if 'right' in data:
                y[start:end,:,14:21] = data['right']
            start = end
    if start!=len(y) or n!=512 or max(seeds)>=10**9 or len(set(plans))!=1:
        raise ValueError('Different supervision split or strategy')
    return y,latent,n,plans[0]


def calibrate_height(y,latent,n,signature,out,relief_mm):
    """Offline arm-label shift; least-squares update of only seven angular channels."""
    from experiments.bare.bare_seating import shifted,Chain
    from experiments.grip.pair_feedback import Arms
    from experiments.stable.stable_net import components,KNOTS
    chain = Chain(Arms().model)
    delta = np.empty((n,991,7),dtype=float)
    for i,goals in enumerate(y):
        part = np.zeros((len(goals),24))
        part[:,17:24] = goals[:,:7]
        new = shifted(chain,part,relief_mm)[1060:2051,17:24]
        if i<n:
            delta[i] = new-part[1060:2051,17:24]
        y[i,1060:2051,:7] = new
    if signature is None:
        return  # A larger motor field will fit all calibrated labels together.
    features = components(latent[:n],out['degree']) @ out['whiten'].numpy()
    change = np.zeros((features.shape[1],y.shape[1],7))
    change[:,1060:2051] = (features.T @ delta.reshape(n,-1)/n).reshape(len(change),991,7)
    windows = np.arange(0,y.shape[1],10*STRIDE)[:,None]+np.arange(KNOTS)
    labels = change[:,windows.clip(max=y.shape[1]-1)].transpose(1,0,2,3)
    hold = np.repeat(labels[BOUNDARY:BOUNDARY+1,:,:1],KNOTS,axis=2)
    target = np.concatenate((labels,hold)).reshape(len(signature),-1)
    design = np.column_stack((signature,np.ones(len(signature))))
    update = np.linalg.pinv(design,rcond=1.e-7) @ target
    np.testing.assert_allclose(design @ update,target,rtol=0.,atol=1.e-7)
    out['weight'].reshape(len(signature[0]),-1,21)[:,:,:7] += torch.tensor(
        update[:-1].reshape(len(signature[0]),-1,7),dtype=torch.float32)
    out['bias'].reshape(-1,21)[:,:7] += torch.tensor(update[-1].reshape(-1,7),dtype=torch.float32)


def rollins(folders,sensor,device,root,labels,turn=False,camera=None):
    from experiments.stable.late_net import JOINTS
    from experiments.common.proprio import Packet
    axes = JOINTS if turn else slice(17,38)
    x,y,v = [],[],[]
    for folder in folders:
        info = load(folder/'initial.json')
        if info.get('camera')!=camera:
            raise ValueError('History recorded with a different camera')
        origin = Path(info.get('reobserved_from',folder))
        if (info['domain']['seed']>=10**9 or info['domain']['pulse'] or 'intervention' in info):
            raise ValueError('Require ordinary development histories')
        if info['scope']=='bare-kinematic-training':
            i = info['index']
            with np.load(root/'visual1/supervision.npz') as data:
                if (not 0<=i<int(data['train']) or data['seeds'][i]!=info['domain']['seed'] or
                        info['labels']!=digest(labels/f'shard{i//128}/labels.npz') or info['autonomous']):
                    raise ValueError('Not a training row')
        elif info['scope']!='heel-free-prefix' and not (turn and info['scope']=='heel-free-turn'):
            raise ValueError('Unsupported history')
        with np.load(folder/'observations.npz') as w:
            state = np.concatenate((w['sensors'][:,-1],w['previous'][:,axes]),axis=1)
            if len(state)>(363 if turn else 282) or not np.all(np.diff(w['ticks'])==100):
                raise ValueError('Unaligned learner records')
            if camera:
                from experiments.perception.fisheye_sight import region
                images = np.stack([region(pair) for pair in w['rgb']])
            else:
                images = w['rgb'][:,:,32:64,:32]
            if turn and origin.name in {f'clear{i}' for i in range(4)}:
                # Add training-only teacher telemetry, never world/phase labels.
                path = origin.parent/('smooth'+origin.name[-1])
                if load(path/'source.json')['source']!=str(origin) or len(state)!=282:
                    raise ValueError('Changed continuation source')
                with np.load(path/'packets.npz') as data:
                    at = np.arange(100,8050,100)
                    delayed = at-int(info['domain']['lag_ms'])
                    rows = [data[k][delayed].reshape(len(at),-1) for k in Packet.__annotations__]
                    more = np.column_stack([*rows,data['desired'][at-1][:,axes]]).astype('f')
                state = np.vstack((state,state[-1:],more))
                if camera:
                    # Real fisheye views along the continuation (the turning
                    # arm can occlude the lamp window); quiet boundary kept.
                    frames = folder.parent/path.name
                    record = load(frames/'source.json')
                    if (record['camera']!=camera or record['continuation']!=str(path) or
                            record['world']!=digest(path/'world.npz')):
                        raise ValueError('Changed continuation frames')
                    with np.load(frames/'frames.npz') as data:
                        np.testing.assert_array_equal(data['at'],at)
                        later = np.stack([region(pair) for pair in data['rgb']])
                    images = np.concatenate((images,images[-1:],later))
                else:
                    # No camera capture in the offline continuation. Reuse an off
                    # lamp feature for training only and the last quiet boundary.
                    images = np.concatenate((images,np.repeat(images[-1:],len(more)+1,axis=0)))
            ids = np.arange(0,len(state),STRIDE)
            x.append(state[np.maximum(0,ids[:,None]-LAGS)])
            y.extend((ids//STRIDE).tolist())
            v.append(images[ids])
    with torch.no_grad():
        return (torch.tensor(np.vstack(x),device=device),torch.tensor(y,device=device),
                sensor(torch.from_numpy(np.vstack(v))).to(device))


def train(root,labels,visual,dest,gpu=False,epochs=40,refine=None,extra=(),relief_mm=0.,turn=False,
          camera=None,machine=None):
    torch.set_num_threads(1)
    torch.manual_seed(97438)
    device = 'cuda' if gpu else 'cpu'
    dest.mkdir(exist_ok=False,parents=True)
    y,latent,n,plan = training_data(root,labels)
    prior = torch.load(root/'field9/actor.pt',map_location='cpu',weights_only=True)
    if prior['visual']!=digest(root/'visual1/visual.npz') or digest(visual)!=load(visual.parent/'fit.json')['visual']:
        raise ValueError('Changed visual model')
    if turn:
        from experiments.bare.bare_turn import extend
        from experiments.stable.late_net import BothHands,FULL,context
        if relief_mm:
            calibrate_height(y,latent,n,None,None,relief_mm)
        y = extend(y,labels.parent)
        signature,out = angular(y[:n],latent[:n],5,dwell=BOUNDARY,expand=context)
        out['axes'] = 29
    else:
        signature,out = angular(y[:n],latent[:n],5,dwell=BOUNDARY)
        if relief_mm:
            calibrate_height(y,latent,n,signature,out,relief_mm)
    # The archived raw eye features are not used; the historical hash binds
    # the proprioception templates, not the new image regressor.
    x,_ = histories(root/'packets1',y,prior['visual'],FULL) if turn else histories(root/'packets1',y,prior['visual'])
    lamp = prior['machine']
    pairs = root/'machine1'
    if camera:
        # Lamp CNN and pairs rendered by the same camera as the actor input.
        from experiments.perception.fisheye_sight import VERSION
        machine_path = machine/'machine.pt'
        state = torch.load(machine_path,map_location='cpu',weights_only=True)
        if camera!=VERSION or state['camera']!=camera or load(visual.parent/'fit.json')['camera']!=camera:
            raise ValueError('Mixed camera models')
        lamp,pairs = state['machine'],machine
    elif machine:
        raise ValueError('Lamp CNN replacement requires a camera')
    machine = Machine().eval()
    machine.load_state_dict(lamp)
    representations = []
    with torch.no_grad():
        for i in range(4):
            with np.load(pairs/f'{i}.npz') as data:
                rgb = torch.from_numpy(data['pairs'])
            representations.append(machine(rgb.flatten(0,1)).reshape(len(rgb),2,8))
    tr,va = torch.cat(representations[:3]).to(device),representations[-1].to(device)
    net = (BothHands(sight=True,trunk=True) if turn else Field(sight=True)).to(device)
    x = torch.tensor(x,device=device)
    net.calibrate(x[:n].flatten(0,1))
    net.std[45:155] *= 2.
    if refine:
        parent = torch.load(refine,map_location='cpu',weights_only=True)
        for key in ('weight','bias','whiten'):
            expected,updated = parent[key],out[key]
            if key!='whiten' and not turn:
                expected,updated = [v.reshape(-1,21)[:,7:] for v in (expected,updated)]
            torch.testing.assert_close(expected,updated,atol=1.e-7,rtol=0.)
        net.load_state_dict(parent['net'])
    if extra:
        rx,ry,rv = rollins(extra,machine,device,root,labels,turn,camera)
    signature = torch.tensor(signature,dtype=torch.float32,device=device)
    count = len(signature)-1
    lags = torch.tensor(LAGS,device=device)
    opt = torch.optim.AdamW(net.parameters(),lr=.00022 if refine else .0014,weight_decay=.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    stats = []
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(n*count,device=device).split(384):
            sample,key,view = augment(x[:n],ids,count,tr,lags)
            if extra:
                j = torch.randint(len(rx),(96,),device=device)
                sample,key,view = torch.cat((sample,rx[j])),torch.cat((key,ry[j])),torch.cat((view,rv[j]))
            noise = torch.randn_like(sample)*.027+torch.randn_like(sample[:,:1])*.04
            noise[:,:,221:] *= .07
            sample += net.std*noise
            sample[:,:,:221] = torch.where(torch.rand(len(sample),1,1,device=device)<.2,net.mean[:221],sample[:,:,:221])
            loss = F.softplus((2. if refine else 0.)-net(sample,view)*signature[key]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        schedule.step()
        if (epoch+1)%5==0 or epoch+1==epochs:
            net.eval()
            with torch.no_grad():
                k = torch.arange(count,device=device).repeat(len(x)-n)
                scene = torch.arange(n,len(x),device=device).repeat_interleave(count)
                inputs = x[scene[:,None],(k[:,None]*STRIDE-lags).clip(min=0)]
                on = ((k*STRIDE>=157)&(k<BOUNDARY)).long()
                views = va[torch.arange(len(k),device=device)%len(va),on]
                logits = torch.cat([net(a,b) for a,b in zip(inputs.split(384),views.split(384),strict=True)])
                error = (logits.tanh()-signature[k]).abs().amax(1)
                row = dict(epoch=epoch+1,loss=float(loss.detach()),windows=len(k),wrong=int((error>1.).sum()),
                           max_error=float(error.max()))
                stats.append(row)
                print(row,flush=True)
    with (dest/'actor.pt').open('xb') as f:
        torch.save(dict(**out,visual=digest(visual),machine=lamp,confidence=prior['confidence'],
                        net=net.cpu().state_dict(),**(dict(camera=camera) if camera else {})),f)
    scope = 'supervision through landing' if turn else 'synthetic supervision to loaded return only'
    save(dest/'fit.json',dict(scope=scope,train=n,validation=len(x)-n,
                              prior_sensors=digest(root/'field9/actor.pt'),plan=plan,stats=stats,relief_mm=relief_mm,
                              extra=[str(p) for p in extra],weights=digest(dest/'actor.pt'),camera=camera,
                              machine=digest(machine_path) if camera else None))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','labels','visual','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--turn',action='store_true')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--refine',type=Path)
    p.add_argument('--relief-mm',type=float,default=0.)
    p.add_argument('--extra',nargs='+',type=Path,default=[])
    p.add_argument('--camera',choices=('h2-fisheye-1',))
    p.add_argument('--machine',type=Path)
    train(**vars(p.parse_args()))
