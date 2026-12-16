"""Offline visual motor-field fit from aligned training-only action labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from coforobo_h2.proprio import actuator_map
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareStation
from coforobo.policy.motor_field import polynomial, register
from coforobo.policy.pickup_bc import park
from coforobo.teacher.bare_labels import Chain
from experiments.student.split import representatives

ROOT=Path('out/student04')


def load_examples():
    split=json.loads(Path(__file__).with_name('split01.json').read_text())
    manifest=json.loads(Path('out/student03/manifest.json').read_text())
    names=[]
    images=[]
    actions=[]
    measured=[]
    for part in ('train','val'):
        for name in representatives(split[part]):
            with np.load(ROOT/'data'/(name+'.npz'),allow_pickle=False) as a:
                if str(a['source'])!=manifest[part][name]['sha256']:
                    raise ValueError('Wrong demonstration')
                images.append([cv2.imdecode(a[k],0) for k in ('left','right')])
                actions.append(a['desired'])
                measured.append(a['measured'])
                names.append(name)
    train_count=len(list(representatives(split['train'])))
    return names,train_count,np.stack(images),np.stack(actions).astype(float),np.stack(measured)


def filters(images,exclude=None):
    centers=[]
    templates=[]
    for side,cam in enumerate(images.transpose(1,0,2,3)):
        score=cv2.GaussianBlur(cam.std(0),(0,0),12)
        if exclude is not None:
            yy,xx=np.indices(score.shape)
            cy,cx=exclude[side]
            score[(yy-cy)**2+(xx-cx)**2<150**2]=0
        y,x=np.unravel_index(score.argmax(),score.shape)
        region=cam[:,y-46:y+46,x-46:x+46]
        medoid=int(np.argmin(((region.astype(float)-region.mean(0))**2).mean((1,2))))
        centers.append([y,x])
        templates.append(region[medoid])
    return dict(centers=np.array(centers),templates=np.array(templates))


def canonical(chain,raw):
    # Resolve redundant shoulder/elbow configurations consistently before
    # averaging. This is offline training-label processing only.
    start=np.broadcast_to(raw.mean(0),raw.shape)
    p,r,_=chain.fk(raw.reshape(-1,7))
    val,pos,ang=chain.solve(start.reshape(-1,7),p,r)
    return val.reshape(raw.shape),float(pos.max()),float(ang.max())


def regress(design,y,reg=.02):
    d=design.shape[1]
    penalty=np.eye(d)*reg
    penalty[0,0]=0.
    transform=np.linalg.solve(design.T@design+penalty,design.T)
    return np.tensordot(transform,y,axes=1)


def relabel_seating(chain,raw):
    """Offline clearance augmentation of training labels, not a runtime motion."""
    # Keep the rim farther from the backplate and reduce downward loading
    # during contact. A smooth label transition preserves approach velocity.
    subset=raw[:,1000:]
    p,r,_=chain.fk(subset.reshape(-1,7))
    u=np.clip(np.arange(subset.shape[1])/90.,0.,1.)
    p+=np.tile((u*u*(3-2*u))[:,None]*[-.00125,-.00053,.00042],(len(raw),1))
    value,mm,deg=chain.solve(subset.reshape(-1,7),p,r)
    if max(mm.max(),deg.max())>.001:
        raise ValueError('Unreachable training augmentation')
    raw[:,1000:]=value.reshape(subset.shape)


def loo(features,y,reg=.02):
    errors=[]
    for k in range(len(y)):
        keep=np.r_[0:k,k+1:len(y)]
        penalty=np.eye(features.shape[1])*reg
        penalty[0,0]=0.
        coef=np.linalg.solve(features[keep].T@features[keep]+penalty,features[keep].T@y[keep])
        errors.append(features[k]@coef-y[k])
    return np.sqrt(np.mean(np.square(errors),axis=0))


def select_patch(left,x,target,half=30):
    """Choose a left-eye texture patch by leave-one-out training error only."""
    best=None
    for cy in range(60,400,16):
        for cx in range(60,560,16):
            region=left[:,cy-half:cy+half,cx-half:cx+half]
            medoid=region[int(np.argmin(((region.astype(float)-region.mean(0))**2).mean((1,2))))]
            try:
                code=np.stack([register([image],[(cy,cx)],[medoid])[0][:2] for image in left])
            except cv2.error:
                continue
            if code.std(0).min()<.05:
                continue
            z=(code-code.mean(0))/code.std(0)
            score=float(np.sqrt(np.mean(loo(np.c_[x,z],target)**2)))
            if best is None or score<best[0]:
                best=(score,(cy,cx),medoid,code.mean(0),code.std(0))
    if best is None:
        raise ValueError('No trainable patch')
    return best


def coupling(model,q,frames):
    """Offline: right-arm joint change that keeps the right wrist fixed in the left wrist frame."""
    left=Chain(model,'left')
    right=Chain(model,'right')
    result=np.zeros((q.shape[1]//10,7,7))
    counts={}
    eps=.002
    for f in frames:
        ql=q[:,f*10+9,17:24]
        qr=q[:,f*10+9,31:38]
        pl,rl,_=left.fk(ql)
        pr,rr,_=right.fk(qr)
        local=np.einsum('nji,nj->ni',rl,pr-pl)
        orient=rl.transpose(0,2,1)@rr
        matrix=np.zeros((len(ql),7,7))
        valid=np.ones(len(ql),dtype=bool)
        for i in range(7):
            moved=ql.copy()
            moved[:,i]+=eps
            p2,r2,_=left.fk(moved)
            goal_p=p2+np.einsum('nij,nj->ni',r2,local)
            goal_r=r2@orient
            solved,mm,deg=right.solve(qr,goal_p,goal_r)
            # Drop demonstrations at a joint limit for this frame.
            valid&=(mm<.05)&(deg<.05)
            matrix[:,:,i]=(solved-qr)/eps
        counts[f]=int(valid.sum())
        if valid.sum()>=len(ql)//2:
            result[f]=matrix[valid].mean(0)
    return result,counts


ROT_MM=100.  # weight of relative wrist rotation, mm per rad


def relative(model,q):
    """Right wrist pose in the left wrist frame from the robot's own joint angles."""
    from scipy.spatial.transform import Rotation
    left,right=Chain(model,'left'),Chain(model,'right')
    pl,rl,_=left.fk(q[:,17:24])
    pr,rr,_=right.fk(q[:,31:38])
    pos=np.einsum('nji,nj->ni',rl,pr-pl)*1000
    return pos,rl.transpose(0,2,1)@rr,Rotation


def centering(model,x,sensors,frames,reg=.02):
    """Offline: linearised relative-pose feedback for the bimanual tamp (no runtime solver)."""
    total=sensors.shape[1]
    target=np.zeros((total,6))
    gain_l=np.zeros((total,6,7))
    gain_r=np.zeros((total,6,7))
    base=np.zeros((x.shape[1],total,6))
    mask=np.zeros(total)
    keys=np.tensordot(x,regress(x,sensors,reg),axes=1)
    for f in frames:
        q=sensors[:,f]
        pos,rot,Rotation=relative(model,q)
        mean=Rotation.from_matrix(rot).mean()
        def code(p,r):
            return np.c_[p,ROT_MM*(mean.inv()*Rotation.from_matrix(r)).as_rotvec()]
        pose=code(pos,rot)
        target[f]=pose.mean(0)
        for side,dest,cols in (('l',gain_l,range(17,24)),('r',gain_r,range(31,38))):
            for j,col in enumerate(cols):
                moved=q.copy()
                moved[:,col]+=.001
                dest[f,:,j]=((code(*relative(model,moved)[:2])-pose)/.001).mean(0)
        k=keys[:,f]
        base[:,f]=regress(x,code(*relative(model,k)[:2]),reg)
        mask[f]=1.
    return dict(center_T=target,center_Jl=gain_l,center_Jr=gain_r,center_R=base,center_mask=mask)


def train_full(target,lags=(),tamper=False,couple=False,center=False):
    """Same model family over the complete teacher episode; training scenes only."""
    cv2.setNumThreads(1)
    names,n,images,actions,measured=load_examples()
    info=Path('out/contact_rl/bare_dataset_single_100_meta/episodes')/names[0]/'result.json'
    model,_=BareStation.from_record(json.loads(info.read_text())['domain']).build(fixed=True)
    chain=Chain(model)
    order=actuator_map(model)
    visual=filters(images[:n])
    other=filters(images[:n],visual['centers'])
    codes=np.stack([register(pair,**visual)[0] for pair in images[:n]])
    codes2=np.stack([register(pair,**other)[0][:2] for pair in images[:n]])
    mean,scale=codes.mean(0),codes.std(0)
    shift,spread=codes2.mean(0),codes2.std(0)
    x=np.column_stack([polynomial((codes-mean)/scale),(codes2-shift)/spread])
    visual.update(secondary=other['centers'],patches=other['templates'],shift=shift,spread=spread)
    full=[]
    for name in names[:n]:
        with np.load(Path('out/student05/complete')/(name+'.npz'),allow_pickle=False) as a:
            np.testing.assert_array_equal(a['desired'][:800],actions[len(full)])
            full.append((a['desired'].astype(float),a['measured'][:,order].astype(float)))
    frames=min(min(len(m),len(d)//10) for d,m in full)
    report={}
    if tamper:
        right=Chain(model,'right')
        wrist=np.stack([np.stack([right.fk(d[None,f,31:38])[0][0] for f in range(3900,4200,20)]).mean(0)
                        for d,_ in full])*1000
        score,center,patch,shift3,spread3=select_patch(images[:n,0],x,wrist)
        code3=np.stack([register([image],[center],[patch])[0][:2] for image in images[:n,0]])
        x=np.column_stack([x,(code3-shift3)/spread3])
        visual.update(third=np.array([center]),third_patch=patch[None],third_shift=shift3,third_spread=spread3)
        report.update(third=list(center),loo_right_wrist_mm=score)
    q=np.stack([d[:frames*10] for d,_ in full])
    sensors=np.stack([m[:frames] for _,m in full])
    arm=slice(17,24)
    old=q[:,:,arm].copy()
    q[:,:,arm],pos,angle=canonical(chain,old)
    fingers=slice(24,31)
    origin=q[:,:1,fingers]
    q[:,:,fingers]=(origin+1.02*(q[:,:,fingers]-origin)).clip(*model.actuator_ctrlrange[fingers].T)
    nominal=q.reshape(n,frames,10,45)
    sensors[:,1:,arm]+=(q[:,:,arm]-old)[:,9:-1:10]
    prev=np.roll(nominal[:,:,-1],1,axis=1)
    initial=park(model)
    initial[model.joint('head_pitch_joint').qposadr.item()]=.82
    prev[:,0]=initial[model.jnt_qposadr[model.actuator_trnid[:,0]]]
    history=[]
    for lag in lags:
        # The policy keeps its own previous command from lag decisions ago.
        index=np.maximum(np.arange(frames)-lag,0)
        history.append(prev[:,index])
    keys=np.stack([prev,sensors,*history],axis=2)
    permutation=np.random.default_rng(349).permutation(frames)
    extra={'lags':np.asarray(lags,dtype=int)} if lags else {}
    if couple:
        # Fixed training window from tamper approach to the end of pressing.
        fb,counts=coupling(model,q,range(445,520))
        report['coupling_valid']=counts
        extra.update(coupling=fb[permutation].astype('f'),coupling_from=np.arange(17,24),coupling_to=np.arange(31,38))
        report['coupling_frames']=[445,520]
    if center:
        c=centering(model,x,sensors,range(430,560))
        extra.update({k:(v[:,permutation] if k=='center_R' else v[permutation]).astype('f') for k,v in c.items()})
        report['center_frames']=[430,560]
    with target.open('xb') as f:
        np.savez_compressed(f,**visual,**extra,order=order,mean=mean,scale=scale,
                            keys=regress(x,keys)[:,permutation].astype('f'),goals=regress(x,nominal)[:,permutation].astype('f'))
    return dict(**report,n=n,frames=frames,ik_max_mm=pos,ik_max_deg=angle,sha256=hashlib.sha256(target.read_bytes()).hexdigest())


def selfplay(order):
    """Physically audited own rollouts from a separate training seed range."""
    import glob
    plan=json.loads(Path(__file__).with_name('selfplay05.json').read_text())
    images=[]
    labels=[]
    sensors=[]
    seeds=[]
    for path in sorted(glob.glob('out/student05/play/*.json')):
        row=json.loads(Path(path).read_text())
        seed=row['seed']
        if not plan['train_start']<=seed<plan['train_start']+plan['train_count']:
            raise ValueError('Held-out seed in self-play data')
        if not row['passed']:
            continue
        if not (row['replay'] and row['valid_dose'] and row['basket_g']>=17.64 and row['samples']==20000):
            raise ValueError('Unverified rollout')
        with np.load(Path(path).with_suffix('.npz')) as a:
            lag=int(a['lag'])
            cmd=a['commands'].astype(float)
            obs=a['observations']
            images.append([cv2.imdecode(a[k],0) for k in ('left','right')])
        if len(obs)<200:
            continue
        # Block k starts at the k-th delivered decision; labels are the
        # commands the plant actually executed at 10 ms resolution.
        block=cmd[lag:lag+20000]
        block=np.r_[block,np.repeat(block[-1:],2000*10-len(block),axis=0)]
        labels.append(block[9::10][:2000])
        sensors.append(obs[:200,-266:-221][:,order])
        seeds.append(seed)
    return np.stack(images),np.stack(labels),np.stack(sensors),seeds


def train(target,frames=66,relief=False,firm=False,play=False):
    cv2.setNumThreads(1)
    names,n,images,actions,measured=load_examples()
    demos=n
    info=Path('out/contact_rl/bare_dataset_single_100_meta/episodes')/names[0]/'result.json'
    model,_=BareStation.from_record(json.loads(info.read_text())['domain']).build(fixed=True)
    chain=Chain(model)
    order=actuator_map(model)
    measured=measured[:,:,order].astype(float)
    visual=filters(images[:n])
    codes=np.stack([register(pair,**visual)[0] for pair in images])
    mean,scale=codes[:n].mean(0),codes[:n].std(0)
    design=polynomial((codes-mean)/scale)
    if frames>80:
        other=filters(images[:n],visual['centers'])
        codes2=np.stack([register(pair,**other)[0][:2] for pair in images])
        shift,spread=codes2[:n].mean(0),codes2[:n].std(0)
        design=np.column_stack([design,(codes2-shift)/spread])
        visual.update(secondary=other['centers'],patches=other['templates'],shift=shift,spread=spread)
        long=[]
        feedback=[]
        for name in names[:n]:
            with np.load(ROOT/'long'/(name+'.npz'),allow_pickle=False) as data:
                np.testing.assert_array_equal(data['desired'][:800],actions[len(long)])
                long.append(data['desired'])
                feedback.append(data['measured'])
        actions=np.stack(long).astype(float)
        training_q=np.stack(feedback)[:,:,order].astype(float)
        if play:
            more_images,more_actions,more_q,used=selfplay(order)
            extra=np.stack([register(pair,**{'centers':visual['centers'],'templates':visual['templates']})[0]
                            for pair in more_images])
            extra2=np.stack([register(pair,centers=other['centers'],templates=other['templates'])[0][:2]
                             for pair in more_images])
            more=np.column_stack([polynomial((extra-mean)/scale),(extra2-shift)/spread])
            # Demonstration rows first; validation rows remain excluded from fitting.
            design=np.r_[design[:n],more,design[n:]]
            actions=np.r_[actions,more_actions]
            training_q=np.r_[training_q,more_q]
            n=n+len(used)
    else:
        training_q=measured[:n]
    x=design[:n]
    q=actions[:n,:frames*10].copy()
    arm=slice(17,24)
    old=q[:,:,arm].copy()
    q[:,:,arm],pos,angle=canonical(chain,old)
    if relief:
        relabel_seating(chain,q[:,:,arm])
    if firm:
        # Global training augmentation of finger excursion, no timing rule.
        fingers=slice(24,31)
        # Self-play labels were executed by field04 and already contain it.
        origin=q[:demos,:1,fingers]
        q[:demos,:,fingers]=(origin+1.02*(q[:demos,:,fingers]-origin)).clip(*model.actuator_ctrlrange[fingers].T)
    # Train centres for encoder state and preceding position command. Align
    # proprioception to the same redundancy choice as the motor labels.
    sensors=training_q[:,:frames].copy()
    nominal=q.reshape(n,frames,10,45)
    sensors[:,1:,arm]+=(q[:,:,arm]-old)[:,9:-1:10]
    prev=np.roll(nominal[:,:,-1],1,axis=1)
    initial=park(model)
    initial[model.joint('head_pitch_joint').qposadr.item()]=.82
    prev[:,0]=initial[model.jnt_qposadr[model.actuator_trnid[:,0]]]
    keys=np.stack([prev,sensors],axis=2)
    permutation=np.random.default_rng(349).permutation(frames)
    wk=regress(x,keys)[:,permutation]
    wg=regress(x,nominal)[:,permutation]
    with target.open('xb') as f:
        np.savez_compressed(f,**visual,order=order,mean=mean,scale=scale,keys=wk.astype('f'),goals=wg.astype('f'))
    # Held-out imitation only, never used to fit, pick a reference, or execute.
    p,r,_=chain.fk(measured[:,35,arm])
    y=np.c_[p[:,:2]*1000,np.rad2deg(Rotation.from_matrix(r@r[0].T).as_rotvec()[:,2])]
    rows=np.r_[design[:demos],design[n:]]
    diff=rows[demos:]@regress(rows[:demos],y[:demos])-y[demos:]
    return dict(n=n,demos=demos,centers=visual['centers'].tolist(),ik_max_mm=pos,ik_max_deg=angle,
                val_wrist_rms=np.sqrt(np.mean(diff**2,axis=0)).tolist(),
                sha256=hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extend',action='store_true')
    parser.add_argument('--relief',action='store_true')
    parser.add_argument('--firm',action='store_true')
    parser.add_argument('--play',action='store_true')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--memory',action='store_true')
    parser.add_argument('--tamper',action='store_true')
    parser.add_argument('--couple',action='store_true')
    parser.add_argument('--center',action='store_true')
    args=parser.parse_args()
    if args.full or args.memory or args.tamper or args.couple or args.center:
        name=('field10' if args.center else 'field09' if args.couple else 'field08' if args.tamper
              else 'field07' if args.memory else 'field06')
        path=Path('out/student05')/(name+'.npz')
        result=train_full(path,(5,10,20,30) if args.memory or args.tamper or args.couple or args.center else (),
                          args.tamper or args.couple or args.center,args.couple,args.center)
        path.with_suffix('.json').write_text(json.dumps(result,indent=2))
        print(result)
        raise SystemExit
    if args.firm and args.relief:
        parser.error('Choose one augmentation')
    full=args.extend or args.relief or args.firm
    ident=4 if args.firm else 3 if args.relief else 2 if args.extend else 1
    out=ROOT/f'field{ident:02d}.npz'
    if args.play:
        out=Path('out/student05/field05.npz')
    report=train(out,frames=200 if full or args.play else 66,relief=args.relief,firm=args.firm or args.play,
                 play=args.play)
    out.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(report)
