"""Fit absolute joint goals and image reliability; only export observation networks and dense readouts."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.stable.stable_net import Field, Reliability, components, STRIDE, LAGS, LATENT, ARMS, KNOTS
from experiments.stable.stable_fit import observations


def angular(y, context, degree, *, dwell=None, expand=components):
    # Separate the dependence on visible joint factors from the dependence
    # on sensor history. These time-aligned target tensors stay offline.
    f = expand(context,degree)
    u,s,v = np.linalg.svd(f,full_matrices=False)
    whiten = v.T*np.sqrt(len(f))/s
    flat = y.reshape(len(y),-1)
    coeff = ((u.T/np.sqrt(len(f))) @ flat).reshape(len(s),-1,y.shape[2])
    knots = np.arange(0,y.shape[1],STRIDE*10)[:,None]+np.arange(KNOTS)
    examples = coeff[:,knots.clip(max=y.shape[1]-1)].transpose(1,0,2,3)
    if dwell is not None:
        steady = np.repeat(examples[dwell:dwell+1,:,:1],KNOTS,axis=2)
        examples = np.concatenate([examples,steady])
    target = examples.reshape(len(examples),-1)
    mean = target.mean(0)
    centered = target-mean
    # Supervise distributed activations by a random sketch of future motor
    # variation, not time, step index, phase names or action classes. Identical
    # future commands have identical training targets, including stationary holds.
    eig, axes = np.linalg.eigh(centered @ centered.T)
    projection = np.random.default_rng(7053).standard_normal((len(eig),LATENT))
    sketch = (axes*np.sqrt(eig.clip(0.)/(eig.clip(0.)+.001))) @ projection
    signature = np.where(sketch>=0.,1.,-1.)
    w = np.linalg.pinv(signature,rcond=1e-7) @ centered
    err = np.max(abs(signature @ w-centered))
    print('angular compression', err, flush=True)
    if err>.00002:
        raise ValueError('Lossy angular projection')
    return signature, dict(whiten=torch.tensor(whiten), weight=torch.tensor(w,dtype=torch.float32),
                           bias=torch.tensor(mean,dtype=torch.float32),degree=degree)


def histories(packet_dir, y, fingerprint, indices=ARMS):
    refs = []
    for path in sorted(packet_dir.glob('*.npz')):
        with np.load(path) as src:
            if src['visual'].item()!=fingerprint:
                raise ValueError('Incompatible packet source')
            refs.append((src['previous'],src['sensors'],src['raw']))
    if len(refs)!=3:
        raise ValueError('Require three screened training histories')
    # The synthetic sensor channels translate measured tracking deviations
    # onto a new IK label. They are not independent physical trials.
    previous = y[:,::10].copy()
    count = previous.shape[1]
    aug = np.zeros((len(y),count,221),dtype='f')
    for i, (commands,sensors,_) in enumerate(refs):
        x = aug[i::len(refs)]
        at = np.arange(count).clip(max=len(sensors)-1)
        if count-len(sensors)>2:
            raise ValueError('Missing reference history')
        x[:] = sensors[at]
        if len(indices)==29:
            from experiments.stable.late_net import JOINTS
            targets = commands[at][:,JOINTS]
        else:
            targets = commands[at,17:17+len(indices)]
        x[:,:,indices] += previous[i::len(refs)]-targets[None]
    return np.concatenate([aug,previous],axis=2), refs


def confidence(refs, device):
    # Supervise by how well a reading predicts the calibrated stationary
    # motor code. Include physically occluded images beyond the approach.
    pose = torch.tensor(np.vstack([r[1][:,ARMS] for r in refs]),device=device)
    error = torch.tensor(np.vstack([r[2]-r[2][:5].mean(axis=0) for r in refs]),device=device)
    target = error.abs().amax(1) < .20
    yes, no = [torch.where(t)[0] for t in (target,~target)]
    model = Reliability().to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(500):
        j = torch.cat([a[torch.randint(len(a),(96,),device=device)] for a in (yes,no)])
        # Counterfactual low-error readings at occluded joint configurations
        # should not cause uncontrolled drift from a single spurious estimate.
        e = error[j].clone()
        e[96:120] *= .05
        logits = model(pose[j]+torch.randn_like(pose[j])*.012,e+torch.randn_like(e)*.03)
        loss = F.binary_cross_entropy_with_logits(logits,target[j].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        print('reliability',len(yes),model(pose,error).sigmoid()[:12].cpu().numpy().round(4),flush=True)
    return model.cpu()


def extend(root,visual,y):
    with np.load(visual/'supervision.npz') as data:
        keys = data['seeds']
    blocks = []
    offset = 0
    for i in range(5):
        with np.load(root/f'late{i}'/'targets.npz') as data:
            part = data['goals'][:,:,17:45]
            np.testing.assert_array_equal(keys[offset:offset+len(part)],data['seeds'])
        blocks.append(part)
        offset += len(part)
    late = np.vstack(blocks)
    np.testing.assert_allclose(late[:,0,:21],y[:,-1],atol=1.e-6)
    start = np.broadcast_to(late[:,:1,21:],(*y.shape[:2],7))
    return np.concatenate([np.concatenate([y,start],axis=2),late],axis=1)


def complete(root,visual,y):
    from experiments.stable.late_net import JOINTS
    with np.load(visual/'supervision.npz') as data:
        keys = data['seeds']
    blocks = []
    n = 0
    for i in range(5):
        with np.load(root/f'finish{i}'/'targets.npz') as data:
            goals = data['goals'][:,:,JOINTS]
            np.testing.assert_array_equal(keys[n:n+len(goals)],data['seeds'])
        blocks.append(goals)
        n += len(goals)
    tail = np.vstack(blocks)
    np.testing.assert_allclose(tail[:,0,1:],y[:,-1],atol=1.e-6)
    np.testing.assert_array_equal(tail[:,0,0],0.)
    prefix = np.concatenate((np.zeros_like(y[:,:,:1]),y),axis=2)
    return np.concatenate([prefix,tail],axis=1)


def visited(folders, sensor, device,full=False):
    """Offline additional histories, preserving the refused decision itself.

    This is correction of the next nominal motor readout on the learner state,
    not a contact recovery label after a failed lift.
    """
    import json
    histories, labels, images = [], [], []
    for folder in folders:
        info = json.loads((folder/'initial.json').read_text())
        if ('intervention' in info or info['domain']['seed']>=1000000000 or
                info['requested'] not in ((426,600) if full else (426,))):
            raise ValueError('Expected ordinary development roll-in')
        from experiments.stable.late_net import JOINTS
        with np.load(folder/'observations.npz') as data:
            axes = JOINTS if full else slice(17,45)
            x = np.concatenate([data['sensors'][:,-1],data['previous'][:,axes]],axis=1)
            ids = np.arange(0,len(x),STRIDE)
            if not np.all(np.diff(data['ticks'])==100) or len(ids)>info['requested']//STRIDE:
                raise ValueError('Unaligned learner data')
            images.append(data['rgb'][ids,:,32:64,:32])
            histories.append(x[np.maximum(0,ids[:,None]-LAGS)])
            labels.extend((ids//STRIDE).tolist())
    with torch.no_grad():
        view = sensor(torch.from_numpy(np.vstack(images))).to(device)
    return torch.tensor(np.vstack(histories),device=device),torch.tensor(labels,device=device),view


def train(root, visual, packets, dest, gpu, epochs, degree, pairs=None, late=False, settle=None,
          rollins=(), full=False, refine=None):
    if full and not (late and pairs):
        raise ValueError('Full model requires both hands and visual conditioning')
    dest.mkdir(exist_ok=False,parents=True)
    device = 'cuda' if gpu else 'cpu'
    torch.manual_seed(97338)
    torch.set_num_threads(2)
    y, truth, pred, n = observations(root,visual)
    hashes = digest(visual/'visual.npz')
    dwell = None
    if pairs:
        from experiments.stable.machine_train import BOUNDARY, augment, counterfactual, images
        np.random.seed(39811)
        dwell = BOUNDARY
    indices, expand, network = ARMS, components, Field
    if late:
        from experiments.stable.late_net import context, BothHands, BOTH
        indices, expand, network = BOTH, context, BothHands
        y = extend(root,visual,y)
    if full:
        from functools import partial
        from experiments.stable.late_net import FULL
        indices, network = FULL,partial(network,trunk=True)
        y = complete(root,visual,y)
    signature, out = angular(y[:n],truth[:n],degree,dwell=dwell,expand=expand)
    if late:
        out['axes'] = len(indices)
    if refine:
        if not (full and rollins):
            raise ValueError('Refinement requires labelled full-policy histories')
        from experiments.tamping.coordinated import coupled
        old = torch.load(refine,weights_only=True,map_location='cpu')
        if old['axes']!=29 or old['visual']!=hashes or old['degree']!=degree:
            raise ValueError('Unexpected base')
        torch.testing.assert_close(old['whiten'],out['whiten'],rtol=0.,atol=1.e-7)
        for k in ('weight','bias'):
            a = old[k].reshape(-1,29)
            b = out[k].reshape(-1,29)
            torch.testing.assert_close(a[:,8:],b[:,8:],rtol=0.,atol=1.e-7)
            torch.testing.assert_close(a[:,0],b[:,0],rtol=0.,atol=1.e-7)
            out[k] = old[k]
        # The coordinated head uses the original future-motor encoding with
        # the corrected left-wrist map. Match the input histories to that map.
        z,_ = coupled(y[0,4260,1:8],y[:,4260:])
        y[:,4260:,1:8] = z
    x, refs = histories(packets,y,hashes,indices)
    del y
    changes = None
    if settle:
        import json
        info = json.loads((settle/'initial.json').read_text())
        if info['domain']['seed']>=1000000000 or info['intervention']!='visual-indicator-only':
            raise ValueError('Not a development history')
        with np.load(settle/'observations.npz') as src:
            at = BOUNDARY*STRIDE
            sensor = src['sensors'][at:at+1+info['extension_ms']//100,-1]
            changes = torch.tensor(sensor-sensor[:1],device=device)
    confidence_net = confidence(refs,device)
    x = torch.tensor(x,device=device)
    signature = torch.tensor(signature,device=device,dtype=torch.float32)
    if pairs:
        if refine:
            from experiments.stable.stable_net import Machine
            sensor = Machine().eval()
            sensor.load_state_dict(old['machine'])
            confidence_net.load_state_dict(old['confidence'])
            encoded = []
            with torch.no_grad():
                for i in range(4):
                    with np.load(pairs/f'{i}.npz') as data:
                        views = torch.from_numpy(data['pairs'])
                    encoded.append(sensor(views.flatten(0,1)).reshape(len(views),2,8))
            tr,va = torch.cat(encoded[:3]).to(device),encoded[-1].to(device)
        else:
            sensor, (tr,va) = images(pairs,device)
        out['machine'] = sensor.cpu().state_dict()
    net = network(sight=bool(pairs)).to(device)
    net.calibrate(x[:n].flatten(0,1))
    if rollins:
        if not (late and pairs):
            raise ValueError('Require bimanual model')
        rx, ry, rv = visited(rollins,sensor,device,full)
        net.std[45:155] *= 2.
        print('additional histories',len(rx),flush=True)
    if refine:
        net.load_state_dict(old['net'])
    opt = torch.optim.AdamW(net.parameters(),lr=.00022 if refine else .0014,weight_decay=.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    count = len(signature)-int(bool(pairs))
    lags = torch.tensor(LAGS,device=device)
    sample = torch.arange(count,device=device).repeat(len(x)-n)
    stats = []
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(n*count,device=device).split(384):
            if pairs:
                batch, key, vision = augment(x[:n],ids,count,tr,lags,changes)
            else:
                key = ids%count
                batch = x[ids[:,None]//count,(key[:,None]*STRIDE-lags).clip(min=0)]
                vision = None
            if rollins:
                j = torch.randint(len(rx),(128 if refine else 64,),device=device)
                batch,key,vision = torch.cat((batch,rx[j])),torch.cat((key,ry[j])),torch.cat((vision,rv[j]))
            # Keep actual command histories precise, but train resilience to
            # small off-path histories and domain variation in all sensor groups.
            noise = torch.randn_like(batch)*.027+torch.randn_like(batch[:,:1])*.04
            noise[:,:,221:] *= .07
            batch += net.std*noise
            batch[:,:,:221] = torch.where(torch.rand(len(batch),1,1,device=device)<.20,
                                          net.mean[:221],batch[:,:,:221])
            logits = net(batch,vision)
            loss = F.softplus((2. if refine else 0.)-logits*signature[key]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        schedule.step()
        if (epoch+1)%5==0 or epoch+1==epochs:
            net.eval()
            with torch.no_grad():
                inputs = x[n:][:,(torch.arange(count,device=device)[:,None]*STRIDE-lags).clip(min=0)]
                if pairs:
                    running = ((sample*STRIDE>=157) & (sample<BOUNDARY)).long()
                    eyes = va[torch.arange(len(sample),device=device)%len(va),running]
                    logits = torch.cat([net(group,rgb) for group,rgb in
                                        zip(inputs.flatten(0,1).split(384),eyes.split(384),strict=True)])
                else:
                    logits = torch.cat([net(group) for group in inputs.flatten(0,1).split(384)])
                error = (logits.tanh()-signature[sample]).abs().amax(1)
                failed = (error>1.).reshape(-1,count).sum(0)
                row = dict(epoch=epoch+1,loss=float(loss.detach()),validation=len(error),
                           wrong_sign=int(failed.sum()),max_error=float(error.max()),
                           worst_k=int(failed.argmax()),worst_count=int(failed.max()))
                if refine:
                    replay = torch.cat([net(group,view) for group,view in
                                        zip(rx.split(384),rv.split(384),strict=True)])
                    row['visited_max_error'] = float((replay.tanh()-signature[ry]).abs().max())
                if pairs:
                    row['resume_wait'] = counterfactual(net,x[n:],signature,va)
                print(row,flush=True)
                stats.append(row)
    with (dest/'actor.pt').open('xb') as f:
        torch.save(dict(**out, net=net.cpu().state_dict(),confidence=confidence_net.state_dict(),visual=hashes), f)
    save(dest/'fit.json',dict(train=n,validation=len(x)-n,epochs=epochs,degree=degree,stats=stats,
                               rollins=[str(p) for p in rollins],extra=len(rx) if rollins else 0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','visual','packets','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--pairs',type=Path)
    p.add_argument('--late',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--rollins',nargs='+',type=Path,default=[])
    p.add_argument('--refine',type=Path)
    p.add_argument('--settle',type=Path)
    p.add_argument('--epochs',type=int,default=48)
    p.add_argument('--degree',type=int,default=5)
    train(**vars(p.parse_args()))
