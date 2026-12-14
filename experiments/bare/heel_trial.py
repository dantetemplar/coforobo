"""Short physical branches after autonomous approach. Never a complete cycle.

The teacher uses privileged heel reactions for corrective supervision. The
student only sees hardware packets and past/nominal joint commands. Recorded
nominal commands are replayed for *this local diagnostic only*.
"""
import argparse
from pathlib import Path

import numpy as np

from experiments.common.cell_teacher import save
from experiments.bare.heel_data import restore


def run(folder,dest,mode,path=None,warm=None):
    if mode=='student':
        from experiments.bare.heel_net import Servo
        servo = Servo(path)
    dest.mkdir(exist_ok=False,parents=True)
    c,source,tick,goals = restore(folder,warm=warm)
    failure = None
    q = np.zeros(c.model.nq)
    try:
        for i,nominal in enumerate(goals):
            q[c.pos] = nominal
            if mode=='teacher' and tick+i>=35500:
                c.support_n = 6.
            if mode=='student' and c.controller.history:
                q[c.pos] = servo.correct(nominal,c.controller.history[-1][0])
            failure = c.step(q)
            if failure:
                break
    except (ValueError,RuntimeError,FloatingPointError) as e:
        failure = str(e)
    n = len(c.trace['ctrl'])
    w = {k:np.asarray(v[:n]) for k,v in c.trace.items()}
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f,**w,nominal=goals[:n],end_qpos=c.data.qpos)
    c.controller.save(dest/'packets.npz')
    final = slice(-500,None)
    supported = (w['base_n']>.5) & (w['heel_n']>.1)
    z = 1000*(w['qpos'][:,62]-w['qpos'][0,62])
    held = w['palm_n']+w['right_n'].sum(1)>.5
    ok = not failure and n==len(goals) and np.all(supported[final]) and np.all(w['grip_n']>.5)
    ok = ok and np.all(z[-100:]>90.) and np.all(held[z>3])
    delta = np.stack([h[6] for h in c.controller.history[:n]])-goals[:n]
    result = dict(source=str(source),tick=tick,mode=mode,seed=c.domain.seed,samples=n,failure=failure,
                  supported_lift=bool(ok),heel_final_N=float(w['heel_n'][final].mean()),
                  base_final_N=float(w['base_n'][final].mean()),gaps_air_ms=int(np.sum((z>3)&~supported)),
                  heel_peak_N=float(w['heel_n'].max()),lift_mm=float(z[-1]),correction_mrad=float(abs(delta).max()*1000))
    if mode=='control':
        with np.load(source/'world.npz') as data:
            result['max_drift'] = {k:float(abs(data[k][tick:tick+n]-w[k]).max())
                                   for k in ('qpos','qvel','ctrl','heel_n','base_n','grip_n')}
    save(dest/'result.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('mode',choices=('teacher','control','student'))
    p.add_argument('--path',type=Path)
    p.add_argument('--warm',type=Path)
    run(**vars(p.parse_args()))
