"""Post-hoc native replay of each field5 vs field5+PPO attempt, including failures."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.bare.audit_bare import actor,physics
from experiments.common.bare import BareStation,VERSION
from experiments.bare.bare_residual import AXES
from experiments.bare.bare_turn import evaluate
from experiments.common.cell_teacher import save
from experiments.common.proprio import Packet
from experiments.bare.run_bare_ppo import policies,controller
from experiments.common.stable_review import load


def replay_residual(folder,model,visual,weights,limits,blocks,issued,lag,plan):
    servo_type,loader,period = controller(plan)
    servo = servo_type(loader(weights,model,visual),limits)
    with np.load(folder/'packets.npz') as data:
        signals = {k:data[k] for k in Packet.__annotations__}
    with np.load(folder/'decisions.npz') as data:
        ticks,x,a = (data[k] for k in ('ticks','obs','latent'))
    if len(ticks)!=load(folder/'result.json')['decisions']:
        raise ValueError('Different decision count')
    np.testing.assert_array_equal(ticks,lag+period*np.arange(len(ticks)))
    forecast = np.vstack(blocks)
    position = 0
    for t,obs,latent in zip(ticks,x,a,strict=True):
        while position<t:
            servo.append(Packet(**{k:v[position] for k,v in signals.items()}))
            position += 1
        control = forecast[t-lag:t-lag+period]
        applied,actual,action = servo.adjust(control,issued[t-1])
        np.testing.assert_array_equal(actual,obs)
        np.testing.assert_array_equal(action,latent)
        target = issued[t:t+period]
        np.testing.assert_array_equal(applied[:len(target)],target)
        if not len(target):
            raise ValueError('Missing issued commands')
    if not ticks[-1]<len(issued)<=ticks[-1]+period:
        raise ValueError('Truncated decision stream')
    diff = issued[lag:]-forecast[:len(issued)-lag]
    np.testing.assert_array_equal(np.delete(diff,AXES,axis=1),0.)
    return dict(decisions=len(ticks),first_change_ms=int(lag+np.flatnonzero(abs(diff).max(1)>0.)[0]),
                peak_mrad=(abs(diff[:,AXES]).max(0)*1000).tolist(),decision_hash=digest(folder/'decisions.npz'))


def check(root,base,experiment,condition,index,mode):
    plan,model,visual,motor = policies(root,base,experiment)
    seed = plan['held'][index]
    cfg = BareStation.draw(seed)
    name = condition+str(index)
    folder = root/name
    info = load(folder/'initial.json')
    report = load(folder/'result.json')
    if condition not in plan['conditions']:
        raise ValueError('Unplanned condition')
    rl = condition!='bc'
    expected = dict(actor=digest(model),visual=digest(visual))
    if rl:
        expected.update(residual=digest(motor))
        if load(folder/'attempt.json')!=dict(seed=seed,plan=digest(root/'plan.json'),residual=digest(motor)):
            raise ValueError('Different reserved attempt')
    if (info['scope']!=('heel-free-turn-ppo' if rl else 'heel-free-turn') or info['weights']!=expected
            or info['tool']!=VERSION or 'intervention' in info or seed>=10**9 or report['seed']!=seed
            or info['domain']!=json.loads(json.dumps(asdict(cfg)))):
        raise ValueError('Different policy or scene')
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    with np.load(folder/'packets.npz') as data:
        issued = data['desired']
    n = len(w['nominal'])
    if len(issued) not in (n,n+1) or (len(issued)>n and not report['failure']):
        raise ValueError('Mismatch in command count')
    actual = evaluate(w,cfg,report['failure'],report['return_tick'])
    if any(v!=report[k] for k,v in actual.items()):
        raise ValueError('Different physical diagnosis')
    m,bed = cfg.build()
    lag = cfg.rgb_lag_ms
    np.testing.assert_array_equal(issued[:lag],w['nominal'][:lag])
    if not rl:
        np.testing.assert_array_equal(issued[:n],w['nominal'])
    if mode=='actor':
        blocks = []
        test = actor(folder,cfg,m,model,visual,w['nominal'] if rl else issued,report['failure'],True,
                     residual=motor if rl else None,blocks=blocks)
        if rl:
            test.update(replay_residual(folder,model,visual,motor,m.actuator_ctrlrange,blocks,issued,lag,plan))
    else:
        test = physics(folder,cfg,m,bed,w,report['failure'],report['return_tick'],issued,corrected=rl)
    return dict(name=name,mode=mode,seed=seed,world=digest(folder/'world.npz'),result=digest(folder/'result.json'),
                landed=report['landed'],through_return=report['through_return'],**test)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','experiment'):
        p.add_argument(key,type=Path)
    p.add_argument('condition',choices=('bc','rl','fast'))
    p.add_argument('index',type=int,choices=range(4))
    p.add_argument('mode',choices=('actor','physics'))
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = check(args.root,args.base,args.experiment,args.condition,args.index,args.mode)
    dest = args.root/f'{args.condition}{args.index}_{args.mode}.json'
    if args.check:
        if result!=load(dest):
            raise ValueError('Different audit')
    else:
        save(dest,result)
    print({k:v for k,v in result.items() if k not in ('contacts','violations')},len(result.get('violations',[])),flush=True)
