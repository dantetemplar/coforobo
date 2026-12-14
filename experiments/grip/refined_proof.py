"""Post-process one existing development record, never run the policy or resample.

Check the gated geometry *before* producing any demonstration. An old sparse
receipt alone is insufficient. The paired review remains the cohort verdict.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.dense_clearance import inspect as steel
from experiments.common.proximal_gap import load_floor
from experiments.grip.refined_manifest import verify as inputs
from experiments.stable.review_screened import exposure_violation,proximal_violation
from experiments.common.stable_receipt import preflight,verify
from experiments.common.stable_review import load


def coverage(touch,normal):
    # The only legal middle-finger contact is wood. Threshold and saturation
    # can discard force. The distal sum therefore gives an upper bound on
    # proximal load when subtracted from the recorded whole digit normal.
    lower = load_floor(touch,normal)
    distal = touch[1:,1,11:14]
    if (not np.isfinite(normal).all() or np.any(normal<0.) or
            not np.isfinite(distal).all() or np.any(distal<0.)):
        raise ValueError('Invalid load stream')
    upper = normal[:-1,1]-distal.sum(1)
    if np.any(lower>upper+1.e-7):
        raise ValueError('Inconsistent finger force partition')
    # Include the last integration even though it has no subsequent packet.
    possible = np.r_[upper+1.e-7,normal[-1,1]]>.5
    checked = np.r_[lower,0.]>.5
    return int(checked.sum()),np.flatnonzero(possible & ~checked).tolist()


def screen(root,series,group,index):
    if inputs(root,series)!=load(root/f'{series}_inputs.json'):
        raise ValueError('Inputs have changed')
    plan,review = [root/f'{series}{group}_{k}.json' for k in ('plan','review')]
    records = load(review)['records']
    if index not in range(len(records)) or not records[index]['success']:
        raise ValueError('Not a physical candidate')
    entry = records[index]
    folder = root/f'{series}{group}_{index}'
    if entry['trial']!=folder.name or entry['hash']!=digest(folder/'world.npz'):
        raise ValueError('Trial identity mismatch')
    dense = steel(folder)
    if (dense['world']!=entry['hash'] or dense['samples']!=entry['samples'] or
            [dense]!=load(root/(folder.name+'_steel.json'))['records']):
        raise ValueError('Different dense steel audit')
    if dense['hit_count']:
        return 'steel intersection'
    if exposure_violation(root,folder,entry):
        return 'exposure violation'
    proximal = proximal_violation(folder,entry)
    stored, = load(root/(folder.name+'_prox.json'))['records']
    if {k:v for k,v in proximal.items() if k!='recomputed'}!=stored:
        raise ValueError('Different proximal audit')
    if proximal['violations']:
        return 'proximal gap'
    with np.load(folder/'packets.npz') as p,np.load(folder/'world.npz') as w:
        count,uncertain = coverage(p['touch'],w['right_n'])
    if count!=proximal['checked'] or uncertain:
        raise ValueError(f'Unresolved proximal load: {len(uncertain)} samples')
    if load(folder/'clearance.json')['intersections']:
        return 'station intersection'
    checked,_ = preflight(root,plan,review,index)
    if checked!=folder:
        raise ValueError('Changed preflight path')
    return None


def process(root,series,group,index,*,check=False):
    reason = screen(root,series,group,index)
    folder = root/f'{series}{group}_{index}'
    receipt = root/(folder.name+'_receipt.json')
    if reason:
        print(folder.name,'REJECTED',reason,flush=True)
        if receipt.exists():
            raise ValueError('Conflicting receipt')
        return
    plan,review = [root/f'{series}{group}_{k}.json' for k in ('plan','review')]
    if not check:
        from experiments.stable.stable_movie import render
        if receipt.exists() or any((folder/f'{name}.{ext}').exists() for name in ('cycle','section')
                                   for ext in ('jpg','mp4','json','partial.mp4')):
            raise FileExistsError('Refusing to overwrite movie or receipt')
        render(folder)
        render(folder,short=True)
        save(receipt,verify(root,plan,review,index))
    if load(receipt)!=verify(root,plan,review,index):
        raise ValueError('Development receipt has changed')
    print(folder.name,'verified development record only',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('series')
    p.add_argument('group',type=int,choices=(0,1))
    p.add_argument('index',type=int)
    p.add_argument('--check',action='store_true')
    process(**vars(p.parse_args()))
