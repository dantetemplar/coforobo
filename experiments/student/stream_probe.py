"""CPU equivalence and latency of policy heads only, not a physical score."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from coforobo.policy.dense_student import StreamingStudent, load_dense
from coforobo.policy.visual_student import MEMORY
from experiments.student.fit import history_indices


@torch.inference_mode()
def probe(model,frames,sensors):
    stream = model.stream()
    windows = history_indices(torch.zeros(len(frames),dtype=torch.long))
    times: dict[str,list[float]] = {'window':[],'stream':[]}
    errors = []
    for i,window in enumerate(windows):
        def measure(key,call,index=i):
            start = perf_counter()
            result = call()
            if index>=MEMORY:
                times[key].append((perf_counter()-start)*1000)
            return result
        def full(h=window):
            return model(frames[h][None],sensors[h][None])
        def step(j=i):
            return stream.step(frames[j:j+1],sensors[j:j+1])
        if i%2:
            a = measure('window',full)
            b = measure('stream',step)
        else:
            b = measure('stream',step)
            a = measure('window',full)
        torch.testing.assert_close(a,b,rtol=0.,atol=2.e-6)
        errors.append(float((a-b).abs().max()))
    kv = sum(cache.storage.nbytes for cache in [*stream.images,*stream.body] if cache.storage is not None)
    medians = {k:float(np.median(v)) for k,v in times.items()}
    return dict(max_abs=max(errors),kv_bytes=kv,median_ms=medians,speedup=medians['window']/medians['stream'])


def run(steps=40,checkpoint=None):
    if steps<3*MEMORY:
        raise ValueError('Need warmup and at least two ring wraps')
    torch.set_num_threads(1)
    torch.manual_seed(814)
    frames = torch.randn(steps,192,817)
    frames[...,816] = 1.
    sensors = torch.randn(steps,2255)
    path = Path('out/student08/bc.pt')
    old = load_dense(path,'cpu')
    new = load_dense(checkpoint,'cpu') if checkpoint else StreamingStudent().eval()
    if not new.static_memory or old.static_memory:
        raise ValueError('Expected 08 and 09 respectively')
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(inputs='synthetic CPU float32, one thread, no camera or backbone',steps=steps,
                warmup=MEMORY,torch=str(torch.__version__),
                dense08=dict(sha256=sha(path),**probe(old,frames,sensors)),
                stream09=dict(sha256=sha(checkpoint) if checkpoint else None,**probe(new,frames,sensors)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,help='Trained version 09; default is random initialization')
    parser.add_argument('--steps',type=int,default=40)
    print(json.dumps(run(**vars(parser.parse_args())),indent=2,allow_nan=False))
