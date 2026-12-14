"""Paired development intervention on the right servo only, not a scored series.

Each process restarts from the randomized empty-hand scene. Replay the exact
prior RGB crops to remove EGL jitter, not the actions. All commands are newly
computed. After the common prefix the cameras remain live in both branches.
The external harness can replace just the 33 right taxels sent to the right
correction network with an aligned stream from the other scene. No manipulation
of simulator state, other sensor paths, nominal goals, or physical scoring.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.stable.run_stable import run
from experiments.common.stable_review import load

START = 45000
STOP = 52000
MODES = ('sham','exchange')


def exchange(packet,index,lag,donor,mode):
    if mode not in MODES:
        raise ValueError('Unknown diagnostic')
    relative = index+1-lag-START
    if mode=='sham' or not 0<=relative<STOP-START:
        return packet
    touch = packet.touch.copy()
    touch[1] = donor[relative]
    return replace(packet,touch=touch)


def models(root):
    return dict(actor=root/'field9/actor.pt',visual=root/'visual1/visual.npz',
                wrist=root/'wrist7/wrist.pt',hand=root/'fine4/hand.pt')


def plan(root,dest):
    pair = ['seat1_0','seat1_2']
    paths = models(root)
    weights = {k:digest(p) for k,p in paths.items()}
    rows = []
    for name in pair:
        folder = root/name
        info = load(folder/'initial.json')
        cfg = info['domain']
        if ('intervention' in info or info['scope']!='full-development' or cfg['seed']>=10**9
                or cfg['pulse'] or any(info[k]!=v for k,v in weights.items())
                or load(folder/'prefix.json')['samples']!=60000+cfg['rgb_lag_ms']):
            raise ValueError('Expected an uninterrupted ordinary development source')
        rows.append(dict(name=name,seed=cfg['seed'],lag=cfg['rgb_lag_ms'],
                         files={k:digest(folder/k) for k in ('initial.json','observations.npz','world.npz','packets.npz')}))
    if rows[0]['seed']==rows[1]['seed']:
        raise ValueError('Require distinct donor scene')
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'plan.json',dict(scope='selected diagnostic only; not reliability',modes=list(MODES),
                               weights=weights,rows=rows,start=START,stop=STOP))


def streams(root,dest,index):
    spec = load(dest/'plan.json')
    if (spec['start'],spec['stop'],spec['modes'])!=(START,STOP,list(MODES)) or index not in (0,1):
        raise ValueError('Different intervention')
    if {k:digest(p) for k,p in models(root).items()}!=spec['weights']:
        raise ValueError('Different controllers')
    source,other = spec['rows'][index],spec['rows'][1-index]
    for rec in (source,other):
        for k,sha in rec['files'].items():
            if digest(root/rec['name']/k)!=sha:
                raise ValueError('Different reference recording')
    with np.load(root/other['name']/'packets.npz') as data:
        begin = START+other['lag']-1
        donor = data['touch'][begin:begin+STOP-START,1].copy()
    if donor.shape!=(STOP-START,33) or not np.isfinite(donor).all():
        raise ValueError('Missing tactile stream')
    return source,other,donor


class Injection:
    extra = 0

    def __init__(self,root,dest,index,mode):
        self.source,self.other,self.donor = streams(root,dest,index)
        self.mode = mode
        self.lag = self.source['lag']
        self.plan = digest(dest/'plan.json')
        with np.load(root/self.source['name']/'observations.npz') as obs:
            self.opening = obs['rgb'][:START//100+1]
        self.inputs = []

    def install(self,env):
        if env._cell.domain.seed!=self.source['seed']:
            raise ValueError('Wrong scene')
        return dict(intervention='right-taxels-'+self.mode,reference=self.source['name'],
                    counterpart=self.other['name'],exchange_plan=self.plan)

    def receive(self,obs,tick):
        exposure = tick-self.lag
        if exposure<=START:
            obs['rgb'][:,192:336,160:336] = self.opening[exposure//100]
        return obs

    def wrapper(self):
        original = Hand.correct
        def corrected(controller,nominal,packet):
            index = len(self.inputs)
            if controller.samples!=index:
                raise ValueError('Nonsequential servo packets')
            used = exchange(packet,index,self.lag,self.donor,self.mode)
            self.inputs.append(used.touch[1].copy())
            return original(controller,nominal,used)
        return corrected


def trial(root,dest,index,mode,gpu):
    probe = Injection(root,dest,index,mode)
    paths = models(root)
    folder = dest/f'{index}_{mode}'
    # Process-local patch confined to this standalone diagnostic invocation.
    with patch.object(Hand,'correct',probe.wrapper()):
        run(folder,paths['actor'],paths['visual'],probe.source['seed'],gpu,600,
            probe=probe,wrist=paths['wrist'],hand=paths['hand'])
    with (folder/'received.npy').open('xb') as f:
        np.save(f,np.stack(probe.inputs))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('mode',choices=('plan',*MODES))
    p.add_argument('--index',type=int,choices=(0,1),default=0)
    p.add_argument('--gpu',action='store_true')
    args = p.parse_args()
    if args.mode=='plan':
        plan(args.root,args.dest)
    else:
        trial(args.root,args.dest,args.index,args.mode,args.gpu)
