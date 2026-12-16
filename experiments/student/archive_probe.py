"""Memory diagnostics only: recorded joint compression and a synthetic delayed cue."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from coforobo.policy.consolidation import ARCHIVE, SLOTS, Consolidator
from coforobo.policy.dense_student import ArchiveStudent
from coforobo.policy.visual_student import MEMORY


def compression():
    # The local archive contains encoder readings but not the complete hand bus.
    # Compare summaries in observation space; these are not action predictions.
    parts = json.loads(Path(__file__).with_name('split01.json').read_text())
    files = sorted(Path('out/student05/complete').glob('*.npz'))
    if len(files)!=43 or any(p.stem not in parts['train'] for p in files):
        raise ValueError('Expected 43 training records')
    if len({parts['train'][p.stem]['seed'] for p in files})!=len(files):
        raise ValueError('Duplicate scene')
    rows = []
    for path in files:
        with np.load(path) as a:
            if not (np.diff(a['ticks'])==100).all():
                raise ValueError('Unexpected cadence')
            rows.append(a['measured'])
    n = min(map(len,rows))
    q = torch.from_numpy(np.stack([x[:n] for x in rows]))
    bank = Consolidator()
    for x in q.unbind(1):
        bank.push(x)
    assert bank.counts is not None and bank.keys is not None
    if not (bank.counts.sum(1)==n).all() or not (bank.counts[:,-MEMORY:]==1).all():
        raise ValueError('Incomplete episode')
    def rmse(pred):
        return (q[:,:-MEMORY]-pred[:,:-MEMORY]).square().mean((1,2)).sqrt()*1000
    def expand(means,sizes):
        return torch.stack([x.repeat_interleave(k,dim=0) for x,k in zip(means,sizes,strict=True)])
    # Give both compression schemes exact segment boundaries for scoring only.
    # Uniform uses equal-width offline bins. FIFO extrapolates its oldest sample.
    uniform = q[:,:-MEMORY].tensor_split(ARCHIVE,dim=1)
    equal = torch.cat([x.mean(1,keepdim=True).expand_as(x) for x in uniform]+[q[:,-MEMORY:]],dim=1)
    fifo = q[:,torch.arange(n).clamp_min(n-SLOTS)]
    merged = rmse(expand(bank.keys,bank.counts))
    return dict(train_scenes=len(q),frames=n,archive=ARCHIVE,recent=MEMORY,
                median_mrad=dict(fifo=float(rmse(fifo).median()),uniform=float(rmse(equal).median()),
                                 merged=float(merged.median())),
                better_than_uniform=int((merged<rmse(equal)).sum()))


@torch.inference_mode()
def delayed_cue():
    torch.manual_seed(391)
    policy = ArchiveStudent().eval()
    stream = policy.stream()
    # Identical observations except a one-step tactile pulse on one lane.
    frame = torch.zeros(2,192,817)
    sensors = torch.zeros(2,2255)
    times = []
    shifts = {}
    for i in range(610):
        sensors[0,-111] = 5. if i==4 else 0.
        start = perf_counter()
        out = stream.step(frame,sensors)
        if i>=SLOTS:
            times.append((perf_counter()-start)*1000)
        if i in (0,4,12,32,104,604,609):
            shifts[i] = float((out[0]-out[1]).abs().max())
    if shifts[0]!=0. or shifts[604]<=1.e-6:
        raise ValueError('Failed controlled delay check')
    images = sum(c.storage.nbytes for c in stream.images if c.storage is not None)//2
    motors = sum(c.storage.nbytes for c in stream.body if c.storage is not None)//2
    stream.reset()
    out = stream.step(frame,sensors)
    torch.testing.assert_close(out[0],out[1],rtol=0.,atol=1.e-6)
    return dict(weights='random',pulse_step=4,max_output_difference=shifts,
                visual_kv_bytes_per_lane=images,motor_kv_bytes_per_lane=motors,
                median_ms_batch2=float(np.median(times)),reset_equal=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(dict(compression=compression(),synthetic=delayed_cue()),indent=2,allow_nan=False))
