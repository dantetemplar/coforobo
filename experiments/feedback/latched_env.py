"""Use the already-latched servo packet, never request pre-step encoders twice."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.common.cell_data import CHANNELS,distort,pack,unpack
from experiments.common.cell_teacher import save
from experiments.tamping.run_whole import WholeEnv


class LatchedEnv(WholeEnv):
    """Equivalent delayed observation, for sensor lag >=1. Never step the world twice."""
    def _observe(self):
        c,t = self._cell,self._tick
        cfg = c.domain
        if cfg.lag_ms<1:
            raise ValueError('Require positive telemetry lag')
        if t==0:
            # Bootstrap a single packet at reset, before the servo is active.
            super()._observe()
            return
        if t>1:
            # Process sample t-1 now. Cell.command received that exact packet
            # before applying the last command, after the previous solver latch.
            packet = c.controller.history[-1][0]
            values = {k:getattr(packet,k)[None].astype('f') for k in CHANNELS}
            distort(values,cfg.noise,self._rng)
            self._sensors.append(np.concatenate([values[k].ravel() for k in CHANNELS]))
        if t%100==0:
            rgb = self._eyes.frame(c.data.qpos,c.powder.surface(),c.dose,t).rgb
            self._pending = unpack(pack(rgb,cfg.noise,self._rng))
        if t%100==cfg.rgb_lag_ms:
            self._last,self._pending = self._pending,None

    def observe(self):
        c = self._cell
        index = np.maximum(0,len(self._sensors)-c.domain.lag_ms-np.arange(9,-1,-1)*10)
        return dict(rgb=None if self._last is None else self._last.copy(),
                    sensors=np.stack([self._sensors[j] for j in index]),previous=c.prev.astype('f'))


def benchmark(folder,dest,steps):
    meta = json.loads((folder/'initial.json').read_text())
    if meta['domain']['seed']>=1000000000 or 'intervention' in meta:
        raise ValueError('Development log only')
    with np.load(folder/'world.npz') as data:
        commands = data['desired'][:steps]
    if steps!=len(commands):
        raise ValueError('No such prefix')
    runs = []
    for cls in (WholeEnv,LatchedEnv):
        rows = []
        with cls(meta['domain']['seed']) as env:
            entered = time.perf_counter()
            i = 0
            while i<len(commands):
                j = min(len(commands),i+100 if i else env._cell.domain.rgb_lag_ms)
                obs = env.step(commands[i:j])
                if env.failure:
                    raise ValueError(env.failure)
                rows.append(obs)
                i = j
            runs.append((time.perf_counter()-entered,rows,env._cell.data.qpos.copy()))
    a,b = runs
    np.testing.assert_array_equal(a[2],b[2])
    for key in ('sensors','previous'):
        np.testing.assert_array_equal([r[key] for r in a[1]],[r[key] for r in b[1]])
    errors = [abs(x['rgb'].astype(int)-y['rgb']) for x,y in zip(a[1],b[1],strict=True)]
    result = dict(steps=steps,observations=len(errors),legacy_seconds=a[0],latched_seconds=b[0],
                  sensors_exact=True,goals_exact=True,final_position_exact=True,
                  rgb_max=int(max(x.max() for x in errors)),rgb_mean=float(np.mean([x.mean() for x in errors])))
    save(dest,result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--steps',type=int,default=6100)
    benchmark(**vars(p.parse_args()))
