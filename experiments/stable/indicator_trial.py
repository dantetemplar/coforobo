"""Causal counterfactual: only the visible coffee grinder indicator stays lit longer.

This never delays, increases or otherwise modifies the actual fixed dose. The
plant and student are unaware of the intervention schedule. Not a normal demo.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.stable.run_stable import run


class Indicator:
    def __init__(self, source, extra):
        if extra not in range(3,31,3):
            raise ValueError('Expected added visible activity in units of 300 ms')
        self.source = source
        self.extra = extra
        self.start = 19000
        self.stop = 19200+100*extra
        with np.load(source/'observations.npz') as data:
            self.opening = data['rgb'][:self.start//100]
        if len(self.opening) != self.start//100:
            raise ValueError('Missing reference observations')

    def install(self,env):
        # Use the same physical lamp and on color as an actual exposure. No
        # added pixels, fake plume, motion, changed tool mass or button inputs.
        eyes = env._eyes
        self.lag = env._cell.domain.rgb_lag_ms
        regular = eyes.view.set
        regular(eyes.model,env._cell.powder.surface(),.99,0)
        on = eyes.model.geom('run_lamp').rgba.copy()

        def render(model,height,fill,tick):
            regular(model,height,fill,tick)
            if self.start <= tick < self.stop:
                model.geom('run_lamp').rgba[:] = on
        eyes.view.set = render
        return dict(intervention='visual-indicator-only', reference=str(self.source),
                    on_from=self.start, off_at=self.stop, extension_ms=self.extra*100)

    def receive(self,obs,tick):
        # Retain exact prefix despite EGL/JPEG variations. Every command and
        # sensor packet is still recomputed. Verify prefix after the trial.
        exposure = tick-self.lag
        if exposure<self.start:
            obs['rgb'][:,192:336,160:336] = self.opening[exposure//100]
        return obs


def compare(source,folder):
    info = json.loads((folder/'initial.json').read_text())
    control = json.loads((source/'initial.json').read_text())
    if any(info.get(k)!=control.get(k) for k in ('actor','visual','domain','wrist','hand')) or 'intervention' in control:
        raise ValueError('Unmatched control')
    ref = json.loads((source/'grinding.json').read_text())
    delayed = json.loads((folder/'grinding.json').read_text())
    t = 19200+info['domain']['rgb_lag_ms']
    delta = info['extension_ms']
    with np.load(source/'world.npz') as a, np.load(folder/'world.npz') as b:
        for k in ('qpos','qvel','ctrl','desired','dose','fork_n','grip_n'):
            np.testing.assert_array_equal(a[k][:t], b[k][:t])
        if a['dose'][t-1]!=1. or b['dose'][t-1]!=1.:
            raise ValueError('Not a post-dose branch')
        departures = []
        for w in (a,b):
            supported = np.flatnonzero(w['fork_n']>.25)
            departures.append(int(supported[-1]) if len(supported) else None)
        later = b['desired'][t:t+delta,17:24]
        motion = float(1000*abs(later-b['desired'][t-1,17:24]).max(initial=0.))
        passed = bool(ref['task_success'] and delayed['task_success'] and
                      np.all(b['fork_n'][t:t+delta]>.25) and
                      abs(departures[1]-departures[0]-delta)<100)
    with np.load(source/'observations.npz') as a, np.load(folder/'observations.npz') as b:
        np.testing.assert_array_equal(a['rgb'][:190], b['rgb'][:190])
        for key in ('previous','sensors'):
            np.testing.assert_array_equal(a[key][:193],b[key][:193])
        rgb_shift = float(np.abs(a['rgb'][192].astype(float)-b['rgb'][192]).max())
    return dict(control=ref['task_success'],altered=delayed['task_success'],exact_prefix_ms=t,
                added_ms=delta,departure_ms=departures,active_motion_mrad=motion,
                rgb_delta=rgb_shift,delayed_and_resumed=passed)


def trial(source,folder,path,visual,extra,gpu,wrist=None,hand=None):
    info = json.loads((source/'initial.json').read_text())
    if info['actor']!=digest(path) or info['visual']!=digest(visual) or 'intervention' in info:
        raise ValueError('Different actor or altered reference')
    if info.get('wrist')!=(digest(wrist) if wrist else None):
        raise ValueError('Different wrist')
    if info.get('hand')!=(digest(hand) if hand else None):
        raise ValueError('Different hand')
    probe = Indicator(source,extra)
    run(folder,path,visual,info['domain']['seed'],gpu,info['requested']+extra,probe=probe,wrist=wrist,hand=hand)
    result = compare(source,folder)
    save(folder/'comparison.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source','folder','path','visual'):
        p.add_argument(key,type=Path)
    p.add_argument('extra',type=int)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--wrist',type=Path)
    p.add_argument('--hand',type=Path)
    trial(**vars(p.parse_args()))
