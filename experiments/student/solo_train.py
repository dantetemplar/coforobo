"""Episodic PPO-Clip for Solo. Exact Gaussian ratios in whitened action space."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from coforobo.expert.solo import DIM, NEIGHBORS, SCHEMA, physical_basis

ROOT = Path('out/expert/solo04')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def advantages(returns, lengths):
    # Undiscounted terminal reward. Each control in an episode sees that entire
    # return. The baseline uses OTHER independent episodes only, not future data
    # as a policy input. No bootstrap, shaping, or dependence on episode length.
    r = np.asarray(returns,dtype=float)
    if len(r)<2 or not np.isin(r,[0.,1.]).all() or len(r)!=len(lengths) or min(lengths)<1:
        raise ValueError('Expected independent nonempty binary episodes')
    return np.repeat(r - (r.sum()-r)/(len(r)-1),lengths)


def outcome(row):
    audit = row['audit']
    steps = row['steps']
    if not (0 < steps <= 61000) or audit['physical'] != (audit['failure'] is None):
        raise ValueError('Invalid terminal status')
    # BareCell.contacts can raise after command() but before appending ctrl.
    # The failed action belongs in PPO. Never allow a missing successful tick.
    rejected = not audit['physical'] and audit['failure'].startswith(f'Unexpected contact at {steps/1000:.3f}:')
    if audit['samples'] != steps-int(rejected):
        raise ValueError('Incomplete trace')
    return audit['physical'] and steps==61000


def read_batch(folder, sha, shape):
    plan = json.loads((folder/'plan.json').read_text())
    seeds = plan['seeds']
    if (not plan['sample'] or plan['blind'] or plan['sha256']!=sha or len(set(seeds))!=len(seeds)
            or any(not 0<=s<10**9 for s in seeds)):
        raise ValueError('Need an on-policy training batch')
    returns, lengths, batches = [], [], []
    for seed in seeds:
        row = json.loads((folder/f'{seed}.json').read_text())
        path = folder/f'{seed}.npz'
        passed = outcome(row)
        if (row['seed']!=seed or row['sha256']!=sha or not row['sample'] or row['blind']
                or row['passed']!=passed or row['reward']!=int(passed)
                or digest(path)!=row['data_sha256']):
            raise ValueError('Inconsistent episode receipt')
        with np.load(path) as f:
            record = [f[k] for k in ('ids','phi','x','eps')]
        if any(len(part)!=row['decisions'] or not np.isfinite(part).all() for part in record):
            raise ValueError('Missing or non-finite decision')
        returns.append(row['reward'])
        lengths.append(row['decisions'])
        batches.append(record)
    ids,phi,x,eps = [np.concatenate(part) for part in zip(*batches,strict=True)]
    n,p,d = shape
    t = len(ids)
    if (ids.shape!=(t,NEIGHBORS) or phi.shape!=ids.shape or x.shape!=(t,p) or eps.shape!=(t,d)
            or (ids<0).any() or (ids>=n).any() or not np.allclose(phi.sum(1),1.) or (phi<0).any()):
        raise ValueError('Invalid policy features')
    cols = ids[:,:,None]*p+np.arange(p)
    values = phi[:,:,None]*x[:,None,:]
    h = csr_matrix((values.ravel(),cols.ravel(),np.arange(t+1)*NEIGHBORS*p),shape=(t,n*p))
    h.eliminate_zeros()
    return h,eps,advantages(returns,lengths),dict(returns=returns,lengths=lengths,seeds=seeds)


def surrogate(mu,eps,adv,clip=.2):
    # Common covariance; the Jacobian of the fixed invertible basis cancels.
    kl = .5*np.einsum('ij,ij->i',mu,mu)
    logratio = np.einsum('ij,ij->i',mu,eps)-kl
    ratio = np.exp(logratio)
    bound = ratio.clip(1.-clip,1.+clip)
    active = (ratio-bound)*adv<=0.
    gradient = (active*adv*ratio)[:,None]*(eps-mu)
    return gradient,dict(kl=float(kl.mean()),max_kl=float(kl.max()),clip=float((~active).mean()),
                         objective=float(np.minimum(ratio*adv,bound*adv).mean()))


def optimize(h,eps,adv,epochs=6):
    if not np.any(adv):
        raise ValueError('No contrast: terminal rewards are identical; no PPO update possible')
    shift = np.zeros((h.shape[1],eps.shape[1]))
    mu = np.zeros_like(eps)
    trace = []
    for _ in range(epochs):
        gradient,stats = surrogate(mu,eps,adv)
        direction = h.T @ gradient
        projected = h @ direction
        rms = np.linalg.norm(projected)/np.sqrt(len(adv))
        if rms<1.e-12:
            break
        step = .035/rms
        for _ in range(12):
            candidate = mu+step*projected
            _,new = surrogate(candidate,eps,adv)
            if new['kl']<=.015 and new['max_kl']<=.25 and new['objective']>stats['objective']:
                shift += step*direction
                mu = candidate
                trace.append(new)
                break
            step *= .5
        else:
            break
    if not trace:
        raise ValueError('No acceptable PPO step')
    return shift,trace


def train(actor,batch,out):
    sha = digest(actor)
    with np.load(actor,allow_pickle=False) as f:
        weights = dict(f)
    head = weights['head']
    if str(weights['schema'])!=SCHEMA or head.shape[-1]!=DIM:
        raise ValueError('Not a Solo actor')
    h,eps,adv,report = read_batch(batch,sha,head.shape)
    update,trace = optimize(h,eps,adv)
    delta = physical_basis(update).reshape(head.shape)
    head += delta
    action_rms = np.sqrt(np.mean((h @ delta.reshape(-1,DIM))**2,axis=0))
    joint_rms = np.sqrt(np.mean(action_rms[:-4].reshape(10,45)**2,axis=0))
    if not (joint_rms>0.).all() or not np.isfinite(head).all():
        raise ValueError('Incomplete joint update')
    with out.open('xb') as f:
        np.savez_compressed(f,**weights)
    report.update(sha256=digest(out),parent=sha,trace=trace,decisions=len(adv),
                  joint_rms_rad=joint_rms.tolist(),gain_rms=action_rms[-4:].tolist())
    with out.with_suffix('.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(report)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('actor')
    parser.add_argument('batch')
    parser.add_argument('out')
    args = parser.parse_args()
    train(ROOT/(args.actor+'.npz'),ROOT/args.batch,ROOT/(args.out+'.npz'))
