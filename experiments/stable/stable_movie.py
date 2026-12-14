"""Post-hoc external movie of one specific autonomous attempt, no reruns or motor inputs."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from coforobo.render.stream_video import encode,FPS
from coforobo.render.video_layout import RISE,shot
from experiments.common.bed import FLOOR,ZONE
from experiments.common.cell_teacher import save
from experiments.common.cell_video import camera
from experiments.common.cell_view import SurfaceView
from experiments.common.held_audit import clearance
from experiments.common.press_cell import Station,VERSION
from experiments.tamping.tamp_fix_video import held_camera,section


def events(w):
    # Editing cuts are inferred entirely from the recorded physical events,
    # after termination. No timeline of an expert is required.
    q = w['qpos']
    height = q[:,55]-q[0,55]

    def first(test):
        return int(np.flatnonzero(test)[0])

    def last(test):
        return int(np.flatnonzero(test)[-1])

    seat = first(w['fork_n']>.25)
    depart = last(w['fork_n']>.25)
    returned = first((np.arange(len(q))>depart)&w['steady'])
    yaw = Rotation.from_quat(q[:,[57,58,59,56]]).as_euler('ZYX',degrees=True)[:,0]
    turn = first((np.arange(len(q))>returned)&(abs(yaw-yaw[returned])>1.))
    lower = first((np.arange(len(q))>turn)&(height<.11))
    mat = first((np.arange(len(q))>lower)&(w['base_n']>.5)&(w['heel_n']>.1))
    force = w['tool_forces'][:,2,2]
    z = q[:,62]-q[0,62]
    carry = first(z>.10)
    # Use the first downward crossing *after* reaching the upper part of
    # the lift. The previous condition also matched a rising edge at 100mm.
    high = first(z>.11)
    vertical = first((np.arange(len(q))>high)&(z<.105))
    clear = first((np.arange(len(q))>last(force>.5))&(z>.05))
    park = last(z>.10)
    return dict(insert=first(height>.115),seat=seat,withdraw=depart+500,
                distribute=returned+700,turn=turn,lower=lower,approach_tamper=mat+400,
                carry=carry,vertical=vertical,press=first(force>.5),clear=clear,park=park)


def render(folder,short=False,hands=False):
    info = json.loads((folder/'initial.json').read_text())
    result = json.loads((folder/'result.json').read_text())
    if (info['scope']!='full-development' or info['environment']!=VERSION or 'intervention' in info
            or info['domain']['pulse'] or not result['success']):
        raise ValueError('Expected an ordinary, completed autonomous trial')
    m,_ = Station.from_record(info['domain']).build()
    with np.load(folder/'world.npz') as data:
        w = {k:data[k] for k in ('qpos','dose','fields','loose','initial_height','depth',
                                 'tool_forces','steady','base_n','heel_n','fork_n')}
    q = w['qpos']
    stage = events(w)
    if hands:
        distances = clearance(m,q,stage['turn'])
        save(folder/'hand_distance.json',distances)
        print(distances,flush=True)
        return
    output = folder/('section.mp4' if short else 'cycle.mp4')
    if output.exists() or output.with_suffix('.partial.mp4').exists():
        raise FileExistsError(output)
    m.vis.global_.offwidth,m.vis.global_.offheight = 1280,720
    d = mj.MjData(m)
    first = stage['turn'] if short else 0
    with mj.Renderer(m,height=720,width=900 if short else 1280) as renderer:
        view = SurfaceView(renderer)

        def frame(t):
            d.qpos[:] = q[t]
            mj.mj_forward(m,d)
            if t>0 and w['depth'][t-1].any():
                height = FLOOR+np.minimum(w['loose'],(w['initial_height']-FLOOR-w['depth'][t-1])[ZONE])
            else:
                height = w['fields'][t//100]
            view.set(m,height,w['dose'][t-1] if t else 0.,t)
            if t>=stage['turn']:
                angle = held_camera(t,stage,q[t])
            elif t>=stage['distribute']:
                angle = 218,-54,.34,[.378,.047,q[t,55]-RISE]
            else:
                angle = camera(t,stage,q[t])
            pixels = shot(view,d,*angle)
            if short:
                panel = section(d,height,w['tool_forces'][t,2,2],720)
                pixels = np.hstack((pixels,np.asarray(panel)))
            return Image.fromarray(pixels)

        with output.with_suffix('.jpg').open('xb') as f:
            frame(result['peak_ms']).save(f,format='JPEG',quality=96)
        encode(output,(frame(i) for i in range(first,len(q),1000//FPS)))
    save(output.with_suffix('.json'),dict(first_ms=first,fps=FPS,steps=len(q),cuts=stage))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--short',action='store_true')
    p.add_argument('--hands',action='store_true')
    render(**vars(p.parse_args()))
