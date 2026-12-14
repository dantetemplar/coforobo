"""Independent, write-once post-processing of repeat8. No policy rollout.

Run after the whole physical review is present. Use separate processes for
native geometry/physics and CUDA image replay, and never retry an episode.
"""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.refined_proof import coverage
from experiments.grip.refined_replication import GROUP,SEEDS,manifest
from experiments.stable.review_screened import exposure_violation,proximal_violation,screen,shell_violation
from experiments.common.stable_receipt import preflight,verify
from experiments.common.stable_review import inspect,load


SAMPLES = (4200,4800,5200,5900,7300,10100,11600,12100,15000,16500,17500,18300,18900,
           19300,19800,20300,24500,29000,31700,36000,39500,41200,42300,43700,45000,
           46000,47000,48100,48200,48900,49100,49800,50900,51800,53000,54700,56500,57700,59000)


MODULES = {
    'stable_replay': 'experiments.stable.stable_replay',
    'audit_hands': 'experiments.feedback.audit_hands',
    'stable_physics': 'experiments.common.stable_physics',
    'dense_clearance': 'experiments.common.dense_clearance',
    'exposure_shell': 'experiments.common.exposure_shell',
    'stable_movie': 'experiments.stable.stable_movie',
    'check_shell': 'experiments.common.check_shell',
    'cell_clearance': 'experiments.tamping.cell_clearance',
}


def command(name,*args,cuda=False):
    python = 'accel/.venv/bin/python' if cuda else sys.executable
    subprocess.run([python,'-um',MODULES[name],*map(str,args)],check=True)


def paths(root):
    inputs = root/f'{GROUP}_inputs.json'
    if load(inputs)!=manifest(root):
        raise ValueError('Different frozen inputs')
    plan,review = [root/f'{GROUP}_{k}.json' for k in ('plan','review')]
    data = load(review)
    if data['plan']!=digest(plan) or tuple(row['seed'] for row in data['records'])!=SEEDS:
        raise ValueError('Different physical cohort')
    for i,seed in enumerate(SEEDS):
        attempt = load(root/f'{GROUP}_{i}_attempt.json')
        if attempt!=dict(seed=seed,inputs=digest(inputs)) or data['records'][i]['trial']!=f'{GROUP}_{i}':
            raise ValueError('Missing or mismatched attempt')
    return plan,review


def audit(root,index):
    plan,review = paths(root)
    record = load(review)['records'][index]
    folder = root/record['trial']
    if inspect(folder)!=record:
        raise ValueError('Different score')
    if not record['success']:
        print(folder.name,'physical refusal',record['failure'],flush=True)
        return
    wrist,hand = root/'wrist7/wrist.pt',root/'bothplus1/hand.pt'
    command('stable_replay',folder,root/'field9/actor.pt',root/'visual1/visual.npz','--gpu',cuda=True)
    command('audit_hands',folder,wrist,hand)
    command('stable_physics',folder,'--wrist',wrist,'--hand',hand)
    dense = root/(folder.name+'_steel.json')
    command('dense_clearance',dense,folder)
    exposures = root/(folder.name+'_exposures.json')
    command('exposure_shell',folder,exposures)
    command('exposure_shell',folder,exposures,'--check')
    proximal = proximal_violation(folder,record)
    save(root/(folder.name+'_proximal.json'),proximal)
    command('stable_movie',folder,'--hands')
    command('check_shell',folder,'--output',folder/'shell.json','--include-initial','--times',*SAMPLES)
    from experiments.tamping.cell_clearance import inspect as station
    scene = station(folder,100)
    save(folder/'clearance.json',scene)
    steel, = load(dense)['records']
    if steel['world']!=record['hash'] or steel['samples']!=record['samples']:
        raise ValueError('Different dense input')
    if (steel['hit_count'] or scene['intersections'] or proximal['violations'] or
            shell_violation(load(folder/'shell.json')) or exposure_violation(root,folder,record)):
        print(folder.name,'geometry rejection',flush=True)
        return
    with np.load(folder/'packets.npz') as sensors,np.load(folder/'world.npz') as w:
        count,uncertain = coverage(sensors['touch'],w['right_n'])
    if count!=proximal['checked'] or uncertain:
        raise ValueError('Unresolved load at middle finger')
    preflight(root,plan,review,index)
    command('stable_movie',folder)
    command('stable_movie',folder,'--short')
    receipt = root/(folder.name+'_receipt.json')
    save(receipt,verify(root,plan,review,index))
    if load(receipt)!=verify(root,plan,review,index):
        raise ValueError('Different receipt')


def report(root,check):
    paths(root)
    result = screen(root,GROUP,exposures=True,proximal=True)
    if result['counts']['pending']:
        raise ValueError('Unresolved physical candidate')
    dest = root/f'{GROUP}_screened.json'
    if check:
        if result!=load(dest):
            raise ValueError('Changed cohort verdict')
    else:
        save(dest,result)
    print('Development only',result['counts'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--index',type=int,choices=range(len(SEEDS)))
    mode.add_argument('--report',action='store_true')
    mode.add_argument('--check',action='store_true')
    args = p.parse_args()
    if args.index is not None:
        audit(args.root,args.index)
    else:
        report(args.root,args.check)
