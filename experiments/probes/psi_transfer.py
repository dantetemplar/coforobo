"""CPU probe of the frozen Psi0 v1.1 motor stream, NOT VLA inference.

No Qwen context, zero pooled text. Fresh H2 state/action inputs, one common
Gaussian at the noise endpoint of the flow, train-only ridge readout. At
sigma=1 a prediction of the endpoint is equivalent to noise minus velocity.
Reference: physical-superintelligence-lab/Psi0@1911966, src/psi/models/psi0.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path('out/psi11_transfer')
HEADER = 'b37596bc46d3a1dd23d89369badc93a30e90388c15cee243490892dc5864792f'
SPLIT = 'fce1a06d2e3bad4b48649b07a477b26af85e431a0b5f90fb7453f42ab1a800df'
MANIFEST = '01187eb5fabc38ba9b7bf812a06e2b0e74183d0680a22351d1534d91a387eaef'


def verify(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError(f'Checksum mismatch: {path}')


def examples(measured, desired, trim, lag, frames):
    # The local cache stores goals at 10,20,... ms and sensor deliveries at
    # lag+100*i ms. Decide at the NEXT grid point, never round into the past.
    if not 0<lag<100 or np.any(frames<0):
        raise ValueError('Bad observation timing')
    previous = frames*10+(lag+9)//10-1
    target = previous[:,None]+np.arange(1,31)
    if target.max()>=len(desired):
        raise ValueError('Incomplete chunk')
    state = np.concatenate([measured[frames],desired[previous]],axis=1)
    y = np.concatenate([desired[target]-desired[previous,None],trim[target]],axis=-1)
    return state,y


def sample(seed):
    split,manifest = Path('experiments/student/split01.json'),Path('out/student03/manifest.json')
    verify(split,SPLIT)
    verify(manifest,MANIFEST)
    groups,receipts = json.loads(split.read_text()),json.loads(manifest.read_text())
    rng = np.random.default_rng(seed)
    xs,ys,rows = [],[],[]
    seen = set()
    for key,count in [('train',43),('val',9)]:
        paths = sorted(p for p in Path('out/student04/data').glob('*.npz') if p.stem in groups[key])
        if len(paths)!=count:
            raise ValueError(f'Expected {count} {key} scenes')
        # Stratify over the approach, closure and lift, not by success/error.
        indices = rng.permutation(np.linspace(0,75,count if key=='train' else 2*count,dtype=int))
        for path,frames in zip(paths,indices.reshape(count,-1),strict=True):
            name = path.stem
            meta = Path('out/contact_rl/bare_dataset_single_100_meta/episodes')/name/'result.json'
            domain = json.loads(meta.read_text())['domain']
            if domain['seed'] in seen or domain['seed']!=groups[key][name]['seed']:
                raise ValueError('Invalid split')
            seen.add(domain['seed'])
            with np.load(path) as a:
                if a['source'].item()!=receipts[key][name]['sha256']:
                    raise ValueError('Wrong source cache')
                x,y = examples(a['measured'],a['desired'],a['trim'],domain['rgb_lag_ms'],frames)
            xs.append(x)
            ys.append(y)
            rows.append(dict(group=key,name=name,frames=frames.tolist(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    x,y = (torch.from_numpy(np.concatenate(z)) for z in (xs,ys))
    n = sum(len(row['frames']) for row in rows if row['group']=='train')
    std = x[:n].std(0).clamp_min(.01)
    return (x-x[:n].mean(0))/std,y,n,rows


def linear(w,key,x):
    return F.linear(x,w[key+'.weight'],w[key+'.bias'])


def norm(x):
    return F.layer_norm(x,(x.size(-1),),eps=1.e-6)


def condition(w,t):
    # diffusers CombinedTimestepTextProjEmbeddings. Zero text still has biases.
    phase = t[:,None]*torch.exp(-np.log(10000.)*torch.arange(128)/128)
    def embed(name,x):
        p = 'time_ins_embed.'+name+'_embedder.linear_'
        return linear(w,p+'2',F.silu(linear(w,p+'1',x)))
    return F.silu(embed('timestep',torch.cat([phase.cos(),phase.sin()],1))+
                  embed('text',torch.zeros(len(t),768)))[:,None]


def block(w,i,x,cond,permutation=None):
    """Action stream with VLM keys/values masked out (not zero-valued K/V)."""
    p = f'transformer_blocks.{i}.'
    shift,scale,gate,shift2,scale2,gate2 = linear(w,p+'norm1_act.linear',cond).chunk(6,-1)
    z = norm(x)*(1+scale)+shift
    def heads(name):
        h = linear(w,p+'attn.to_'+name,z).unflatten(-1,(-1,64)).transpose(1,2)
        if name!='v':
            h = F.rms_norm(h,(64,),w[p+'attn.norm_'+name+'.weight'],eps=1.e-6)
        return h
    a = F.scaled_dot_product_attention(heads('q'),heads('k'),heads('v'))
    a = linear(w,p+'attn.to_out.0',a.transpose(1,2).flatten(2))
    # Break learned channel alignment without changing the linear spectra,
    # input adapters, time conditioning, positional embeddings or residuals.
    if permutation is not None:
        a = a.index_select(-1,permutation[0])
    x = x+gate*a
    h = linear(w,p+'ff_act.net.0.proj',norm(x)*(1+scale2)+shift2)
    h = linear(w,p+'ff_act.net.2',F.gelu(h,approximate='tanh'))
    if permutation is not None:
        h = h.index_select(-1,permutation[1])
    return x+gate2*h


def inputs(width):
    return nn.ModuleDict(dict(state=nn.Linear(90,width),
                              action=nn.Sequential(nn.Linear(90,90),nn.GELU(approximate='tanh'),nn.Linear(90,width))))


def features(w,adapter,state,noise,t,permutations=None):
    cond = condition(w,t)
    s = adapter['state'](state)[:,None]+w['state_pos']
    a = adapter['action'](noise)+w['action_proj_in.dec_pos']
    x = torch.cat([s,a.expand(len(s),-1,-1)],1)
    for i in range(12):
        x = block(w,i,x,cond,None if permutations is None else permutations[i])
    shift,scale = linear(w,'action_proj_out.adaLN_modulation.1',cond).chunk(2,-1)
    return norm(x[:,1:])*(1+scale)+shift


def ridge(train_x,train_y,x):
    """Centered ridge with a fixed, scale-relative regularizer, no val tuning."""
    a,b,c = (z.double() for z in (train_x,train_y,x))
    c = c-a.mean(0)
    a = a-a.mean(0)
    kernel = a@a.T
    kernel.diagonal().add_(kernel.diagonal().mean().clamp_min(1.e-12)*.01)
    return (b.mean(0)+(c@a.T)@torch.linalg.solve(kernel,b-b.mean(0))).float()


def readout(z,y,n):
    # A shared linear readout over tokens; subtract train-only per-node means
    # to account for the fixed Gaussian and learned positional offsets.
    bias = z[:n].mean(0)
    target = y[:n].mean(0)
    pred = ridge((z[:n]-bias).flatten(0,1),(y[:n]-target).flatten(0,1),(z[n:]-bias).flatten(0,1))
    return pred.reshape(-1,*target.shape)+target


def metrics(pred,target):
    e = (pred-target).abs()*1000
    if not torch.isfinite(e).all():
        raise ValueError('Nonfinite predictions')
    per_scene = e[:,:, :45].reshape(-1,2,30,45).mean((1,2,3))
    return dict(mae_mrad=e[:,:,:45].mean().item(),mae100=e[:,9,:45].mean().item(),
                mae300=e[:,29,:45].mean().item(),trim_urad=e[:,:,45:].mean().item()*1000,
                by_scene=per_scene.tolist())


def weights():
    from safetensors.torch import load_file
    path = ROOT/'action_header.safetensors'
    verify(path,HEADER)
    w = load_file(str(path))
    if len(w)!=336 or w['action_proj_in.dec_pos'].shape!=(30,1536):
        raise ValueError('Wrong Psi0 release')
    return w


@torch.no_grad()
def probe(seed,variant):
    start = perf_counter()
    torch.manual_seed(seed)
    x,y,n,rows = sample(seed)
    scores = {}
    def add(name,pred):
        scores[name] = metrics(pred,y[n:])
        print(name,scores[name],flush=True)
    add('hold',torch.zeros_like(y[n:]))
    add('mean',y[:n].mean(0))
    add('linear',ridge(x[:n],y[:n].flatten(1),x[n:]).reshape_as(y[n:]))
    if variant!='data':
        w = weights()
        adapter = inputs(1536)
        noise = torch.randn(1,30,90)
        perms = torch.stack([torch.randperm(1536) for _ in range(24)]).reshape(12,2,-1)
        z = []
        for batch in x.split(8):
            z.append(features(w,adapter,batch,noise,torch.tensor([1000.]),
                              perms if variant=='scrambled' else None))
            print('samples',sum(map(len,z)),'seconds',round(perf_counter()-start,2),flush=True)
        add(variant,readout(torch.cat(z),y,n))
    return dict(seed=seed,variant=variant,header=HEADER,split=SPLIT,manifest=MANIFEST,
                rows=rows,scores=scores,seconds=perf_counter()-start)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant',choices=['data','pretrained','scrambled'])
    parser.add_argument('--seed',type=int,default=173)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = probe(args.seed,args.variant)
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/f'{args.variant}_{args.seed}.json').open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
