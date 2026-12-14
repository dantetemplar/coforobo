"""Conservative visual gaps on every loaded right digit in release probes.

The probes saved exact loads by digit but only one individual link load.
Recompute possible links using geometric contacts. Where a digit is split
across links, screen *all* contributors and report the ambiguity. Does not
certify mesh penetration, only separation, and does not score a full task.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.check_shell import mesh_arrays
from experiments.common.press_cell import Station
from experiments.common.proximal_gap import LINK
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load
from experiments.common.tool_geometry import group
from experiments.tamping.ungrip_search import START,END,LONG_END


def loaded_links(loads,candidates):
    if np.shape(loads)!=(4,) or not np.isfinite(loads).all() or min(loads)<0:
        raise ValueError('Invalid load summary')
    for i in np.flatnonzero(loads>.5):
        if not candidates[i]:
            raise ValueError('Missing geometric contact on loaded digit')
        for body in sorted(candidates[i]):
            yield body,len(candidates[i])>1


class Geometry:
    def __init__(self,m):
        import fcl
        self.m = m
        self.d = mj.MjData(m)
        self.wood = m.geom('tamper_walnut').id
        self.knob = {i for i in range(m.ngeom) if group(m.geom(i).name)=='tamper_knob'}
        self.digits = {m.body('right_hand_mount').id:3}
        for i,k in enumerate(('thumb','middle','index')):
            for j in range(3 if i==0 else 2):
                self.digits[m.body(f'right_hand_{k}_{j}_link').id] = i
        self.visible = {}
        for body in self.digits:
            idx, = np.flatnonzero((m.geom_bodyid==body)&(m.geom_group==2))
            self.visible[body] = int(idx)
        self.mesh = {}
        for g in [self.wood,*self.visible.values()]:
            v,f = mesh_arrays(m,g)
            b = fcl.BVHModel()
            b.beginModel(len(v),len(f))
            b.addSubModel(v,f)
            b.endModel()
            self.mesh[g] = b

    def obj(self,g):
        import fcl
        t = fcl.Transform(self.d.geom_xmat[g].reshape(3,3),self.d.geom_xpos[g])
        return fcl.CollisionObject(self.mesh[g],t)

    def audit(self,world,end=END,*,start=START):
        import fcl
        q = world['qpos']
        loads = np.column_stack([world['right_n'],world['palm_n']])
        normal = world['normal']
        if not len(q)==len(loads)==len(normal)==end-start:
            raise ValueError('Truncated local branch')
        known = dict(zip(world['idx'],world['gaps'],strict=True))
        matched = 0
        links = {}
        for t in range(len(q)):
            self.d.qpos[:] = q[t]
            mj.mj_fwdPosition(self.m,self.d)
            candidates = [set() for _ in range(4)]
            for c in self.d.contact:
                for a,b in (c.geom,c.geom[::-1]):
                    if a in self.knob:
                        body = int(self.m.geom_bodyid[b])
                        candidates[self.digits[body]].add(body)
            for body,ambiguous in loaded_links(loads[t],candidates):
                name = self.m.body(body).name
                gap = fcl.distance(self.obj(self.visible[body]),self.obj(self.wood),
                                   fcl.DistanceRequest(),fcl.DistanceResult())
                if not np.isfinite(gap):
                    raise ValueError('Invalid FCL distance')
                gap = max(0.,1000.*gap)
                if name==LINK and t in known:
                    if abs(known[t]-gap)>1e-7:
                        raise ValueError('Different geometry on proximal pad')
                    matched += 1
                row = links.setdefault(name,dict(loaded=0,ambiguous=0,max_gap_mm=0.,at_ms=None,
                                                possible_violations=0,definite_violations=0))
                row['loaded'] += 1
                row['ambiguous'] += int(ambiguous)
                if gap>row['max_gap_mm']:
                    row.update(max_gap_mm=gap,at_ms=start+t)
                if gap>PROTOCOL['max_loaded_gap_mm']:
                    row['possible_violations'] += 1
                    row['definite_violations'] += int(normal[t]>.5 if name==LINK else not ambiguous)
        if matched!=len(known) or not matched:
            raise ValueError('Missing proximal checks')
        return dict(links=links,matched=matched,peak_grip_N=float(loads.sum(1).max()),
                    final_right_N=float(loads[-1].sum()),final_park_N=float(world['park_n'][-1]))


def inspect(folder,probes):
    source = load(folder/'source.json')
    initial = load(Path(source['folder'])/'initial.json')
    if (source['autonomous'] or source['start']!=START or source['end'] not in (END,LONG_END)
            or initial['domain']['seed']>=10**9):
        raise ValueError('Different probe type')
    model,_ = Station.from_record(initial['domain']).build()
    geom = Geometry(model)
    results = load(folder/'results.json')
    records = {}
    for k in probes:
        if results[k]['failure']:
            records[k] = dict(failure=results[k]['failure'])
            continue
        f = folder/(k+'.npz')
        with np.load(f) as data:
            row = geom.audit(data,source['end'])
        if row['links'][LINK]['definite_violations']!=results[k]['violations']:
            raise ValueError('Different proximal violation count')
        records[k] = dict(trace=digest(f),**row)
        print(folder.name,k,[(name,round(data['max_gap_mm'],4),data['possible_violations'])
                             for name,data in row['links'].items()],row['final_right_N'],flush=True)
    return dict(seed=initial['domain']['seed'],records=records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--probes',nargs='+',default=['control','earlier','differential','opposite'])
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = inspect(args.folder,args.probes)
    if args.check:
        if load(args.dest)!=report:
            raise ValueError('Different all-pad gap report')
    else:
        save(args.dest,report)
