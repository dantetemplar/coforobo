"""Bounded, resumable physical waves for the H2 coffee RGB-D corpus."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from time import monotonic

from experiments.probes.warp_epa import FLAT_HASH, STOP_HASHES

SEED_START = 17980000
TARGET = 300


def candidates(start,count,root,*,branches=1):
    from experiments.probes.bare_dataset_stream import make_cluster
    if not 1<=count<=8 or not 1<=branches<=2 or start<0:
        raise ValueError('Expected 1..8 worlds and 1..2 independent landings per seed')
    tasks = []
    for i in range(start,start+count):
        task = make_cluster(i,SEED_START,root/'episodes')
        task['prefix']['seat_support_mm'] = .6
        task['prepared'] = True
        task['landings'] = task['landings'][:branches]
        for land in task['landings']:
            # Distinct station domains, poses, lean and wrist yaw; limit only
            # teacher targets. All physical measurements and gates are unchanged.
            rng = random.Random(f"coffee300/v1/{i}/{land['land_x_mm']}")
            land['sink_mm'] = round(rng.uniform(.39,.55),3)
            land['finishes'] = [dict(yaw_end=round(rng.uniform(58.,65.),3),
                                     press_limit=round(rng.uniform(57.5,60.),3),
                                     plateau=round(rng.uniform(43.,46.),3),tags=['firm_finish'])]
        tasks.append(task)
    return tasks


def validate_result(data):
    from math import isfinite
    info = data['diagnosis']
    metrics = data['metrics']
    physics = data['physics']
    if (data.get('failure') or not info.get('physical') or info.get('failure')
            or data['scope']!='bare-oracle-dataset' or not metrics.get('physical')
            or data['samples']!=info['samples'] or data['samples']!=metrics['samples']
            or data['domain']['seed']!=data['seed'] or data['domain']['coffee']!='hybrid-2'
            or data['params']['seat_support_mm']!=.6 or data['drives']!='unitree_rl_lab/teacher_ff'
            or physics['engine']!='mjlab' or physics['mujoco_warp']!='4.1.0'
            or physics['device']!='cuda:0' or physics['collision_gjk_sha256']!=STOP_HASHES['guarded']
            or physics.get('collision_convex_sha256')!=FLAT_HASH):
        raise ValueError('Rejected teacher or source provenance')
    if (not all(isfinite(float(v)) for v in metrics.values()) or info['grip_gaps_ms']
            or not 50.<info['peak_N']<115. or not .5<info['palm_share'] or not info['base_min_N']>.5
            or not 0<=info['max_offset_mm']<.5 or metrics['spill']>.02 or metrics['tilt_end_deg']>3.
            or metrics['drift_mm']>.25 or metrics['bottom_min_last500_N']<=.5 or metrics['handle_max_N']>1e-9
            or not -15.<metrics['yaw_deg']<-5. or metrics['spread_after_mm']>=metrics['spread_before_mm']):
        raise ValueError('Rejected physical measurements')
    if info['samples']<=0 or not all(isfinite(float(info[k])) for k in ('peak_N','base_min_N','max_offset_mm','palm_share')):
        raise ValueError('Nonfinite quality measurements')
    mass = info['coffee_kg']
    if not (abs(mass['dispensed']-.018)<1e-10 and abs(mass['airborne'])<1e-10
            and 0<=mass['spilled']<=.018*.02 and abs(mass['basket']+mass['spilled']-.018)<1e-10):
        raise ValueError('Unbalanced coffee mass')


class TraceColumn:
    """Append-only physical log: dense snapshots, no per-tick ndarray objects."""
    def __init__(self):
        self.size = 0
        self.data = None

    def __len__(self):
        return self.size

    def __getitem__(self,key):
        if self.data is None:
            raise IndexError('Empty trace')
        return self.data[:self.size][key]

    def __array__(self,dtype=None,copy=None):
        import numpy as np
        return np.array(self[:],dtype=dtype,copy=copy)

    def append(self,value):
        if self.data is None:
            import numpy as np
            sample = np.asarray(value)
            self.data = np.empty((70000,*sample.shape),dtype=sample.dtype)
        if self.size>=len(self.data):
            raise ValueError('Teacher exceeded trace budget')
        self.data[self.size] = value
        self.size += 1


class PacketTape:
    """Record just the float32 sensor/command channels consumed by the writer."""
    def __init__(self,capacity=70000):
        import numpy as np

        from coforobo.lerobot21 import CHANNELS
        self.channels = {k:np.empty((capacity,*shape),'f') for k,shape in CHANNELS.items()}
        self.desired = np.empty((capacity,45),'f')
        self.size = 0

    def __len__(self):
        return self.size

    def __call__(self,packet,desired):
        if self.size>=len(self.desired):
            raise ValueError('Teacher exceeded packet budget')
        for k,values in self.channels.items():
            values[self.size] = getattr(packet,k)
        self.desired[self.size] = desired
        self.size += 1


def prepare(dest,info,world,fields,particles,history,model):
    """Reduce a newly accepted simulation before storing it, not old audit archives."""
    import hashlib

    import numpy as np

    from coforobo.dataset import distort
    from coforobo.lerobot21 import CHANNELS, STRIDE, decision_data, write_rows
    from coforobo.telemetry import privileged
    from coforobo.util import digest

    domain = info['domain']
    rng = np.random.default_rng([info['seed'],312])
    n = len(history)
    decisions = np.arange(domain['rgb_lag_ms'],n,STRIDE)
    ticks = decisions-domain['rgb_lag_ms']
    if isinstance(history,PacketTape):
        desired = history.desired[:n]
        signals = {k:v[:n].copy() for k,v in history.channels.items()}
    else:
        desired = np.array([h[6] for h in history],dtype='f')
        signals = {k:np.asarray([getattr(h[0],k) for h in history],dtype='f') for k in CHANNELS}
    distort(signals,float(domain['noise']),rng)
    sensors = np.column_stack([signals[k].reshape(n,-1) for k in CHANNELS])
    labels = privileged(world,domain,len(ticks))
    actuators = [model.actuator(i).name for i in range(model.nu)]
    columns,features = decision_data(sensors,desired,decisions,domain['lag_ms'],0,0,actuators,
                                    servo=True,labels=labels)
    if n!=info['samples'] or not all(np.isfinite(v).all() for v in columns.values()):
        raise ValueError('Invalid controller capture')
    for key in ('qpos','qvel','ctrl','tool_forces','dose','tamp_n','grip_n','base_n','fork_n','pad_n'):
        if len(world[key])!=n or not np.isfinite(world[key]).all():
            raise ValueError(f'Corrupt {key}')
    dose = world['dose']
    if not len(dose) or dose[-1]!=1.:
        raise ValueError('Incomplete dose')
    first = int(np.flatnonzero(dose>0)[0])
    np.testing.assert_allclose(dose,np.clip((np.arange(n)-first+1)/3500,0.,1.),rtol=0,atol=1e-6)
    if len(fields)!=len(range(0,n,STRIDE)) or not np.isfinite(fields).all():
        raise ValueError('Incomplete surface snapshots')
    if len(particles['particle_offsets'])!=len(fields)+1:
        raise ValueError('Incomplete particle snapshots')
    # Exposure i is the pre-integration state, including the dose at tick i-1.
    fill = np.r_[0.,dose[ticks[1:]-1]]
    with (dest/'render.npz').open('xb') as f:
        np.savez_compressed(f,qpos=world['qpos'][ticks],fields=fields[:len(ticks)],dose=fill,**particles)
    write_rows(dest/'rows.parquet',columns,features)
    info['capture'] = dict(schema='coforobo-prepared-v1',features=features,actuators=actuators,
                           commands_sha256=hashlib.sha256(desired).hexdigest(),
                           poses_sha256=hashlib.sha256(np.ascontiguousarray(world['qpos'])).hexdigest(),
                           rows_sha256=digest(dest/'rows.parquet'),render_sha256=digest(dest/'render.npz'))


def wave(root,start,count,*,branches=1):
    from coforobo.physics import SplitStep
    from experiments.probes.bare_dataset_stream import run_clusters
    physics = SplitStep().provenance()
    if (physics.get('device')!='cuda:0' or physics.get('collision_gjk_sha256')!=STOP_HASHES['guarded']
            or physics.get('collision_convex_sha256')!=FLAT_HASH
            or physics['engine']!='mjlab' or physics['mujoco_warp']!='4.1.0'):
        raise ValueError('Use the guarded + flat-face CUDA overlay; never mix solver versions')
    root = Path(root)
    tasks = candidates(start,count,root,branches=branches)
    log = root/'waves'/f'{start:06}_{count}_{branches}.json'
    if log.exists():
        saved = json.loads(log.read_text())
        if saved['physics']!=physics:
            raise ValueError(f'Cannot resume a different solver: {log}')
        for row in saved['results']:
            if row['status']=='ok':
                receipt = root/'episodes'/row['episode']/'result.json'
                validate_result(json.loads(receipt.read_text()))
        return saved
    for task in tasks:
        if any((root/'episodes').glob(f"ep{task['cid']:04d}_*")):
            raise FileExistsError(f"Incomplete wave with results at {task['cid']}; inspect before retrying")
    start_time = monotonic()
    print('Starting wave',start,count,flush=True)
    results = run_clusters(tasks,teacher_io=True)
    rows = []
    for task,result in zip(tasks,results,strict=True):
        for r in result.get('results',[result]):
            row = {k:v for k,v in r.items() if k in ('status','reason','error','seed','landing','finish','metrics')}
            if row['status']=='ok':
                path = Path(r['dest'])
                validate_result(json.loads((path/'result.json').read_text()))
                row['episode'] = path.name
            rows.append(row)
        if not result['ticks'] or result['status']=='cluster_error':
            raise RuntimeError(f"Infrastructure error on {task['seed']}: {result.get('error')}")
    # Controllers retain cycles through their tactile callbacks. Do not retain
    # an entire trajectory per completed wave in a reused container.
    import gc
    gc.collect()
    report = dict(physics=physics,start=start,count=count,branches=branches,seconds=monotonic()-start_time,
                  ticks=sum(r['ticks'] for r in results),accepted=sum(r['status']=='ok' for r in rows),results=rows)
    log.parent.mkdir(exist_ok=True,parents=True)
    stage = log.with_suffix('.tmp')
    stage.write_text(json.dumps(report,indent=2,allow_nan=False))
    stage.rename(log)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--start',type=int,required=True)
    parser.add_argument('--worlds',type=int,default=4)
    parser.add_argument('--waves',type=int,default=1)
    parser.add_argument('--branches',type=int,default=1)
    parser.add_argument('--target',type=int,default=TARGET,help='Stop after this many accepted seeds across workers')
    args = parser.parse_args()
    if args.waves<1 or args.target<1:
        parser.error('Expected positive wave budget and target')
    import shutil
    args.root.mkdir(parents=True,exist_ok=True)
    for i in range(args.waves):
        accepted = {p.parent.name.split('_')[1] for p in (args.root/'episodes').glob('ep*/result.json')}
        if len(accepted)>=args.target:
            break
        if shutil.disk_usage(args.root).free<8*2**30:
            raise RuntimeError('Less than 8 GiB free; stop before exhausting disk')
        report = wave(args.root,args.start+i*args.worlds,args.worlds,branches=args.branches)
        print('Completed wave',report['start'],'accepted',report['accepted'],'ticks',report['ticks'],
              'seconds',round(report['seconds'],1),flush=True)


if __name__=='__main__':
    main()
