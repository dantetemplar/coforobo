"""One fixed eight-scene development replication of refinery1. Not acceptance.

Each process gets one index. Reserve before loading the simulator, including
on exceptions, so neither a physical refusal nor a crash triggers a retry.
"""
import argparse
from pathlib import Path

from coforobo.perception.dino_encoder import digest, WEIGHTS, SHA256
from experiments.common.cell_teacher import save
from experiments.grip.refined_manifest import verify
from experiments.common.stable_review import load


GROUP = 'repeat8'
SEEDS = tuple(range(17768000,17768008))


def plan(root):
    prior = load(root/'refinery1_plan.json')
    if (prior['hand']!='bothplus1' or not prior['no_retries'] or
            set(SEEDS).intersection(prior['seeds']) or max(SEEDS)>=10**9):
        raise ValueError('Different development cohort')
    return dict(prior,name=GROUP+'_',seeds=list(SEEDS),split='fresh single-policy development')


def manifest(root):
    source = root/'refinery_inputs.json'
    previous = verify(root,'refinery')
    if previous!=load(source) or digest(WEIGHTS)!=SHA256 or load(root/f'{GROUP}_plan.json')!=plan(root):
        raise ValueError('Changed inputs')
    paths = [root/f'{GROUP}_plan.json',source,Path('dino_encoder.py'),Path('pickup_bc.py'),
             Path('robot.py'),Path('head_camera.py'),Path('accel/uv.lock'),Path('uv.lock')]
    paths += [Path(p) for p in (
        'experiments/grip/refined_replication.py',
        'experiments/common/stable_protocol.py',
        'experiments/grip/refined_manifest.py',
        'experiments/tamping/run_whole.py',
        'experiments/common/held_press.py',
        'experiments/common/press_cell.py',
        'experiments/common/cell.py',
        'experiments/common/station.py',
        'experiments/common/tamp_scene.py',
        'experiments/common/controller.py',
        'experiments/common/fusion.py',
        'experiments/common/proprio.py',
        'experiments/common/dex3.py',
        'experiments/common/grinder_fork.py',
        'experiments/common/tool_geometry.py',
        'experiments/common/bed.py',
        'experiments/common/stable_score.py',
        'experiments/stable/late_score.py',
        'experiments/tamping/check_tamp_fix.py',
        'experiments/stable/stable_packets.py',
        'experiments/bare/heel_net.py',
        'experiments/grip/relative_press.py')]
    return dict(scope='development replication only',dino=SHA256,
                inputs={**previous['inputs'],**{str(f):digest(f) for f in paths}})


def reserve(root):
    for path in [*root.glob('*/initial.json'),*root.glob('*plan.json')]:
        data = load(path)
        if not isinstance(data,dict):
            continue
        domain = data.get('domain')
        if isinstance(domain,dict) and domain.get('seed') in SEEDS:
            raise ValueError(f'Existing reset in {path}')
        if set(data.get('seeds',[])).intersection(SEEDS):
            raise ValueError(f'Existing plan in {path}')
    if any(root.glob(GROUP+'*')):
        raise FileExistsError(GROUP)
    save(root/f'{GROUP}_plan.json',plan(root))
    save(root/f'{GROUP}_inputs.json',manifest(root))


def attempt(root,index):
    from experiments.stable.run_stable import run
    if index not in range(len(SEEDS)):
        raise ValueError('Unknown replication index')
    meta = root/f'{GROUP}_inputs.json'
    if manifest(root)!=load(meta):
        raise ValueError('Development fingerprint mismatch')
    cfg = plan(root)
    name = cfg['name']+str(index)
    folder = root/name
    if folder.exists():
        raise FileExistsError(folder)
    save(root/(name+'_attempt.json'),dict(seed=SEEDS[index],inputs=digest(meta)))
    run(folder,root/cfg['version']/'actor.pt',root/'visual1/visual.npz',SEEDS[index],True,600,
        wrist=root/cfg['wrist']/'wrist.pt',hand=root/cfg['hand']/'hand.pt')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--reserve',action='store_true')
    action.add_argument('--check',action='store_true')
    action.add_argument('--index',type=int)
    args = p.parse_args()
    if args.reserve:
        reserve(args.root)
    elif args.check:
        if load(args.root/f'{GROUP}_inputs.json')!=manifest(args.root):
            raise ValueError('Replication inputs have changed')
        print('Frozen development inputs verified:',SEEDS)
    else:
        attempt(args.root,args.index)
