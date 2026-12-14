"""Paired same-input dispersion of three hand networks and their fixed mean.

Use the held-out physical teacher's packets only as an offline diagnostic.
Separate error of the target smoothing / slew inversion from errors of the
neural readout. Command FK here does not predict physical task completion.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand,NOMINAL
from experiments.grip.fine_features import fine
from experiments.common.finish_examples import calibration
from experiments.stable.pack_mean import MEMBERS
from experiments.common.policy import OUT
from experiments.grip.readout_contrast import lever
from experiments.common.stable_review import load
from experiments.grip.train_compress import sensors
from experiments.grip.unload_probe import alignment


WINDOWS = dict(align=(0,1000),press=(1000,3050),unload=(3050,4800),exit=(4800,6900))


def smooth(requests,initial,first,length):
    if not 0<=first<10 or requests.shape[-1]!=14 or len(requests)!=len(range(first,length,10)):
        raise ValueError('Unmatched servo samples')
    result = np.empty((length,14))
    offset = initial.copy()
    target = initial
    for i in range(length):
        if i>=first and (i-first)%10==0:
            target = requests[(i-first)//10]
        offset += ((target-offset)/60.).clip(-.14,.14)
        result[i] = offset
    return result


def decompose(errors):
    # Members x common histories x coordinates. The average of filtered
    # member outputs need not equal filtering the average, due to slew limits.
    if errors.ndim!=3 or not np.isfinite(errors).all():
        raise ValueError('Expected finite aligned vectors')
    center = errors.mean(0)
    common = float(np.mean(np.sum(center**2,axis=-1)))
    spread = float(np.mean(np.sum((errors-center)**2,axis=-1)))
    total = float(np.mean(np.sum(errors**2,axis=-1)))
    np.testing.assert_allclose(total,common+spread,atol=1.e-10)
    return dict(member_rms=total**.5,common_rms=common**.5,spread_rms=spread**.5,
                common_fraction=common/max(1.e-12,total))


def rms(x):
    return float(np.mean(np.sum(x*x,axis=-1))**.5)


@torch.no_grad()
def diagnostic(folder,models,model,stroke,train):
    from scipy.ndimage import gaussian_filter1d
    info = load(folder/'source.json')
    report = load(folder/'report.json')
    if (info['seed'] in train or info['seed']>=10**9 or report['autonomous'] or report['failure']
            or report['unsupported_ms'] or digest(Path(info['source'])/'world.npz')!=info['world']):
        raise ValueError('Not a held-out supported teacher diagnostic')
    ix = alignment(report)
    first = (1-report['stages']['press'])%10
    query = np.arange(first,len(ix),10)
    with np.load(folder/'labels.npz') as data:
        packets = sensors(data,encoder=fine)
        ref = data['desired']
        base = np.tile(data['actor_input'][-1],(len(ix),1))
        base[:,31:45] += stroke[:len(ix)]
        initial = (ref[ix[0]-1,31:]-data['actor_input'][-1,31:])*1000
    common = torch.tensor(np.column_stack((base[query][:,NOMINAL],packets[ix[query]])),dtype=torch.float32)
    predicted = {k:m(common)[1] for k,m in models.items()}
    torch.testing.assert_close(torch.stack([predicted[k] for k in MEMBERS]).mean(0),predicted['mean7'],rtol=0.,atol=0.)
    # The final 600 ms rejoin tail participates in the same Gaussian filter
    # as during training. It is not otherwise included in this measurement.
    at = np.r_[ix,np.arange(ix[-1]+1,ix[-1]+601)]
    full = ref[at,31:]-base[0,31:]+stroke[0]-stroke
    labels = gaussian_filter1d(full*1000.,15.,axis=0)
    labels += 55.*np.gradient(labels,axis=0)
    candidates = {k:v.numpy().astype(float) for k,v in predicted.items()}
    candidates['perfect_labels'] = labels[query].clip(-40.,40.)
    reference = ref[ix,31:]
    all_rows = np.arange(0,len(ix),10)
    xy = lever(model,base,reference,all_rows)
    errors = {}
    for name,pred in candidates.items():
        result = base[:,31:]+.001*smooth(pred,initial,first,len(ix))
        delta = (result-reference)*1000
        errors[name] = dict(point=lever(model,base,result,all_rows)-xy,
                            arm=delta[all_rows,:7],fingers=delta[all_rows][:,[8,11]])
    stats = {}
    for phase,(start,end) in WINDOWS.items():
        keep = (all_rows>=start)&(all_rows<end)
        report = {}
        for name,signal,columns in [('xy_mm','point',slice(2)),('z_mm','point',slice(2,3)),
                                    ('arm_mrad','arm',slice(None)),('finger_mrad','fingers',slice(None))]:
            vectors = {k:err[signal][keep,columns] for k,err in errors.items()}
            values = decompose(np.stack([vectors[k] for k in MEMBERS]))
            values.update({k:rms(v) for k,v in vectors.items()})
            report[name] = values
        stats[phase] = report
    return dict(seed=info['seed'],windows=stats)


def audit(root):
    torch.set_num_threads(1)
    meta = load(root/'mean7/fit.json')
    names = (*MEMBERS,'mean7')
    paths = {k:root/k/'hand.pt' for k in names}
    if [digest(paths[k]) for k in names]!=meta['hashes']+[meta['hand']]:
        raise ValueError('Different ensemble')
    models = {k:Hand(v).model for k,v in paths.items()}
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    stroke = calibration(root)[1]
    rows = [diagnostic(root/f'ostroke{i}',models,m,stroke,meta['train_seeds']) for i in range(4)]
    if len(set(r['seed'] for r in rows))!=4:
        raise ValueError('Repeated scene')
    median = {}
    for window in WINDOWS:
        median[window] = {}
        for signal,metrics in rows[0]['windows'][window].items():
            median[window][signal] = {k:float(np.median([r['windows'][window][signal][k] for r in rows])) for k in metrics}
        x = median[window]['xy_mm']
        print(window,{k:round(x[k],4) for k in ('fine7a','mean7','perfect_labels','spread_rms','common_fraction')})
    return dict(scope='held-out packet diagnostic, commanded FK only; not task success',
                hand=meta['hand'],rows=rows,median=median)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = audit(args.root)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different ensemble diagnostic')
    else:
        save(args.dest,result)
