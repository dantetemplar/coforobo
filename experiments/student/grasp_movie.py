"""Illustration replay, never counted as a new evaluation or used for fitting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from experiments.student.cloud import ROOT, gpu, run
from experiments.student.ppo_cloud import mounts, replay_setup

app=modal.App('coforobo-grasp-movie')
OUT=Path('out/student04')


@app.function(image=gpu,gpu='L4',cpu=1,memory=5376,volumes=mounts,timeout=900,retries=0)
def capture(receipt):
    import io
    from dataclasses import asdict

    import cv2
    import numpy as np
    import torch

    replay_setup()
    from coforobo.env.bare import BareStation
    from experiments.student.grasp_eval import evaluate
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cfg=BareStation.draw(receipt['seed'])
    path=ROOT/'field04'/(receipt['sha256']+'.npz')
    if cfg.coffee!=receipt['coffee'] or hashlib.sha256(path.read_bytes()).hexdigest()!=receipt['sha256']:
        raise ValueError('Mismatched illustration')
    q,heights,mass,fill,particles=[],[],[],[],[]
    def frame(c,t):
        q.append(c.data.qpos.copy())
        heights.append(c.powder.surface().copy())
        mass.append(c.powder.mass_budget()['basket']*1000)
        fill.append(c.dose)
        particles.append(c.powder.particles().copy())
    row=evaluate(asdict(cfg),path,False,20000,capture=frame)
    # The initial stereo pair is re-rendered on another host. This is a new
    # illustration of the same seed, not a byte-identical archived camera feed.
    # evaluate() also runs the exact in-host physics replay with its own commands.
    for key in ('passed','replay','samples','picked','continuous','failure','pickup',
                'dose','valid_dose','coffee_fault','visits'):
        if row[key]!=receipt[key]:
            raise ValueError(f'Cannot reproduce {key}: {row[key]} vs {receipt[key]}')
    if not row['passed'] or not row['replay']:
        raise ValueError('Illustration did not pass both physical checks')
    differences={k:dict(recorded=receipt[k],illustration=v) for k,v in row.items() if v!=receipt[k]}
    blob=io.BytesIO()
    np.savez_compressed(blob,q=q,heights=heights,mass=mass,fill=fill,particles=np.concatenate(particles),
                        offsets=np.cumsum([0,*map(len,particles)]))
    target=ROOT/'field04'/f"frames_{receipt['seed']}.npz"
    target.write_bytes(blob.getvalue())
    run.commit()
    return str(target),hashlib.sha256(blob.getvalue()).hexdigest(),differences


@app.function(image=gpu,gpu='L4',cpu=4,memory=8192,volumes=mounts,timeout=260,retries=0)
def render(receipt,source,sha):
    import io
    import tempfile

    import cv2
    import mujoco as mj
    import numpy as np
    from PIL import Image

    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from coforobo.audit.video import encode
    from coforobo.env.bare import BareStation
    from coforobo.rendering import SurfaceView
    cv2.setNumThreads(1)
    raw=Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError('Frame hash mismatch')
    with np.load(io.BytesIO(raw)) as archive:
        v=dict(archive)
    cfg=BareStation.draw(receipt['seed'])
    m,_=cfg.build(fixed=True)
    d=mj.MjData(m)
    m.vis.global_.offwidth=max(m.vis.global_.offwidth,1280)
    m.vis.global_.offheight=max(m.vis.global_.offheight,720)
    view=SurfaceView(mj.Renderer(m,height=720,width=1280,max_geom=12000))
    def frames():
        cam=mj.MjvCamera()
        for i,q in enumerate(v['q']):
            d.qpos[:]=q
            mj.mj_forward(m,d)
            view.set(m,v['heights'][i],v['fill'][i],40*i,v['particles'][v['offsets'][i]:v['offsets'][i+1]])
            cam.azimuth,cam.elevation,cam.distance=304,-29,1.26
            cam.lookat[:]=[.29,.105,1.35]
            view.update_scene(d,camera=cam)
            rgb=view.render().copy()
            center=d.body('basket').xpos
            cam.azimuth,cam.elevation,cam.distance=283,-24,.49
            cam.lookat[:]=center+[-.050,-.023,.022]
            view.update_scene(d,camera=cam)
            detail=cv2.resize(view.render(),(416,234),interpolation=cv2.INTER_AREA)
            rgb[460:698,838:1258]=[17,24,34]
            rgb[462:696,840:1256]=detail
            cv2.rectangle(rgb,(22,22),(408,66),(17,24,34),-1)
            cv2.putText(rgb,'H2 / VISUAL BC',(35,51),cv2.FONT_HERSHEY_DUPLEX,.62,(106,234,201),1,cv2.LINE_AA)
            cv2.putText(rgb,f"{i/25:05.2f}s    {v['mass'][i]:05.2f}g",(212,51),cv2.FONT_HERSHEY_DUPLEX,.57,(241,245,251),1,cv2.LINE_AA)
            yield Image.fromarray(rgb)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmpfile=Path(tmp)/'demo.mp4'
            encode(tmpfile,frames())
            blob=tmpfile.read_bytes()
    finally:
        view.close()
    dest=ROOT/'field04'/'demo.mp4'
    dest.write_bytes(blob)
    run.commit()
    return len(blob),hashlib.sha256(blob).hexdigest()


@app.function(image=gpu,cpu=1,memory=1024,volumes=mounts,timeout=90,retries=0)
def segment(offset):
    with (ROOT/'field04'/'demo.mp4').open('rb') as f:
        f.seek(offset)
        return f.read(1024*1024)


@app.local_entrypoint()
def main():
    receipt=json.loads((OUT/'field04/dose_new/fresh_1426200000.json').read_text())
    info=OUT/'frames.json'
    if not info.exists():
        info.write_text(json.dumps(capture.remote(receipt)))
    source,sha,differences=json.loads(info.read_text())
    print('Illustration vs original metrics:',differences,flush=True)
    n,digest=render.remote(receipt,source,sha)
    blob=b''.join(segment.map(range(0,n,1024*1024)))
    if hashlib.sha256(blob).hexdigest()!=digest:
        raise ValueError('Corrupt video')
    with (OUT/'field04.mp4').open('xb') as f:
        f.write(blob)
    print(n,digest)
