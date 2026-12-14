"""Four development attempts, first to last, from actual recorded states at ×1."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.perception.dino_encoder import digest
from coforobo.render.stream_video import encode,FPS
from experiments.common.bare import BareStation
from experiments.common.cell_teacher import save
from experiments.common.cell_view import SurfaceView
from experiments.common.stable_review import load


def panel(folder,seed,stack):
    info = load(folder/'initial.json')
    record = load(folder/'result.json')
    if info['scope'] not in ('heel-free-prefix','heel-free-turn','heel-free-turn-ppo') or info['domain']['seed']!=seed or info['domain']['pulse']:
        raise ValueError('Different scene')
    path = folder/'world.npz'
    sha = digest(path)
    for key in ('actor','physics'):
        audit = load(folder.parent/f'{folder.name}_{key}.json')
        if audit['world']!=sha or audit['seed']!=seed or audit['name']!=folder.name:
            raise ValueError('Unverified record')
    with np.load(path) as data:
        q,dose,fields = [data[k] for k in ('qpos','dose','fields')]
    if len(q)!=record['samples'] or len(q)!=audit['exact_steps']:
        raise ValueError('Incomplete trace')
    model,_ = BareStation.from_record(info['domain']).build()
    model.vis.global_.offwidth,model.vis.global_.offheight = 768,432
    renderer = stack.enter_context(mj.Renderer(model,height=432,width=768))
    view = SurfaceView(renderer)
    d = mj.MjData(model)
    camera = mj.MjvCamera()
    # External camera only, track the object to see the wrist and basket.
    def image(t):
        if t>=len(q):
            return np.zeros((432,768,3),np.uint8)
        d.qpos[:] = q[t]
        mj.mj_forward(model,d)
        center = d.body('basket').xpos
        if t>=28000:
            camera.azimuth,camera.elevation,camera.distance = (30,-10,.38) if t>=32600 else (175,-35,.38)
            camera.lookat[:] = center+[-.058,.01,.025]
        elif center[1]<.116:
            camera.azimuth,camera.elevation,camera.distance = 175,-22,.38
            camera.lookat[:] = center+[-.05,-.05,.025]
        else:
            camera.azimuth,camera.elevation,camera.distance = 302,-22,.61
            camera.lookat[:] = [.38,.225,1.22]
        view.set(model,fields[t//100],dose[t-1] if t else 0.,t)
        view.update_scene(d,camera=camera)
        return renderer.render()
    return image,dict(name=folder.name,seed=seed,world=sha,steps=len(q),failure=record['failure'],
                      level_lift=record['level_lift'],through_return=record['through_return'],
                      sampled_contact_violations=len(audit['violations']))


def render(root,series):
    plan = load(root/f'{series}_plan.json')
    output = root/(series+('_landing.mp4' if plan.get('turn') else '_grid.mp4'))
    if len(plan['seeds'])!=4 or not plan['no_retries'] or FPS!=25:
        raise ValueError('Expected four planned single attempts')
    if any(output.with_suffix(ext).exists() for ext in ('.mp4','.partial.mp4','.jpg','.json')):
        raise FileExistsError(output)
    with ExitStack() as stack:
        panels,rows = zip(*(panel(root/f'{series}{i}',seed,stack) for i,seed in enumerate(plan['seeds'])),strict=True)
        length = max(r['steps'] for r in rows)
        def frames():
            for t in range(0,length,40):
                inputs = [p(t) for p in panels]
                image = Image.fromarray(np.vstack([np.hstack(inputs[:2]),np.hstack(inputs[2:])]))
                if t==6000:
                    with output.with_suffix('.jpg').open('xb') as f:
                        image.save(f,format='JPEG',quality=95)
                yield image
        encode(output,frames())
    with av.open(str(output)) as movie:
        stream = movie.streams.video[0]
        times = [float(frame.pts*frame.time_base) for frame in movie.decode(stream)]
        if stream.average_rate!=25:
            raise ValueError('Invalid playback')
        np.testing.assert_allclose(times,np.arange(0,length,40)*.001,rtol=0.,atol=1.e-8)
    save(output.with_suffix('.json'),dict(scope='prefix diagnostics only',panels=rows,
                                          fps=FPS,frames=len(times),sha256=digest(output)))
    print(len(times),output,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('series')
    render(**vars(p.parse_args()))
