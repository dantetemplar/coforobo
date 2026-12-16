"""Synchronized measured replay. Batch sizes use the same pose sequence."""
import gc
import io
import time
from copy import copy

import cv2
import mujoco as mj
import numpy as np
import torch
import warp as wp
from coforobo_h2 import drives
from torch.nn import functional as F

from coforobo.env.bare import BareStation
from coforobo.perception.stereo_rgbd import Eyes, Geometry
from coforobo.policy.dense_student import load_dense
from coforobo.policy.visual_student import JOINTS
from experiments.student.fit import history_indices
from experiments.student.synthetic_depth import SyntheticCamera, millimeters, visible_batch
from experiments.student.vision import encode
from experiments.student.warp_camera import EGLCamera, WarpCamera


def used():
    free,total = torch.cuda.mem_get_info()
    return round((total-free)/2**20)


def warp_trial(model, g, q, width, batch):
    height = g.height if width == g.width else width*3//4
    start = time.perf_counter()
    cam = WarpCamera(copy(model),g,width,height,batch)
    pose = cam.wp.to_torch(cam.d.qpos)
    states = torch.tensor(q,dtype=pose.dtype,device=pose.device).split(batch)
    pose.copy_(states[0])
    torch.cuda.synchronize()
    cam.render()
    wp.synchronize()
    startup = time.perf_counter()-start
    def sequence(read):
        output = []
        t = time.perf_counter()
        for chunk in states:
            pose.copy_(chunk)
            cam.render()
            if read:
                output.append(cam.read())
        torch.cuda.synchronize()
        return (time.perf_counter()-t)*1000/len(q), output
    cam.read()
    samples = [sequence(False)[0] for _ in range(3)]
    host_ms, pairs = sequence(True)
    rgb,z = [np.concatenate(v) for v in zip(*pairs)]
    return dict(setup_first_s=startup, device_ms=float(np.median(samples)), host_ms=host_ms,
                vram_mib=used(), samples_ms=samples),rgb,z


def native_trial(model,g,q,width):
    t = time.perf_counter()
    if width:
        cam = EGLCamera(copy(model),g,width,g.height if width==g.width else width*3//4)
        render = cam.frame
    else:
        cam = Eyes(copy(model),g,renderer='egl')
        sensor = SyntheticCamera(cam)
        fields = np.zeros(812)
        def render(pos):
            return sensor.frame(pos,fields,0.,0)
    try:
        render(q[0])
        setup = time.perf_counter()-t
        t = time.perf_counter()
        frames = [render(pos) for pos in q]
        ms = (time.perf_counter()-t)*1000/len(q)
        rgb,z = [np.stack(v) for v in zip(*frames)]
        return dict(setup_first_s=setup,host_ms=ms,vram_mib=used()),rgb,z
    finally:
        cam.close()


def resize(g, rgb, depth, egl=False):
    h,w = rgb.shape[1:3]
    if (h,w) == (g.height,g.width):
        return rgb, millimeters(depth)
    sy = w/g.width if egl else h/g.height
    x,y = np.meshgrid((np.arange(g.width,dtype='f')+.5)*w/g.width-.5,
                      (np.arange(g.height,dtype='f')+.5-g.height/2)*sy+(h-1)/2)
    def remap(a, mode):
        return np.stack([cv2.remap(v,x,y,mode,borderMode=cv2.BORDER_REPLICATE) for v in a])
    return remap(rgb,cv2.INTER_LINEAR),millimeters(remap(depth,cv2.INTER_NEAREST))


@torch.inference_mode()
def benchmark(domain, data, weights, smoke):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    wp.init()
    wp.set_device('cuda:0')
    # No implicit cross-stream race when accessing Warp buffers from PyTorch.
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    model,_ = BareStation.from_record(domain).build(fixed=True)
    drives.apply(model)
    g = Geometry()
    with np.load(io.BytesIO(data)) as archive:
        q = archive['q']
        sensors = torch.tensor(archive['sensors'],device='cuda')
        live = torch.tensor(archive['vision'],device='cuda')
    if len(q)!=64 or np.unique(q,axis=0).shape[0]<32:
        raise ValueError('Need 64 real poses')
    report = dict(gpu=torch.cuda.get_device_name(), warp=wp.__version__, mujoco=mj.__version__,
                  frames=len(q), initial_mib=used(), rows={})
    rows = report['rows']
    frames = {}
    for w in (0,512,256,g.width):
        key = f'egl{w or g.rw}'
        rows[key], rgb,z = native_trial(model,g,q,w)
        start = time.perf_counter()
        frames[key] = resize(g,rgb,z,egl=True) if w else (rgb,z)
        rows[key]['resize_ms'] = (time.perf_counter()-start)*1000/len(q)
        print(key,rows[key],flush=True)
    for width,batch in ([(256,8)] if smoke else [(512,1),(512,8),(512,32),(256,1),(256,8),(256,32),(256,64),(g.width,32)]):
        key = f'warp{width}x{batch}'
        gc.collect()
        torch.cuda.empty_cache()
        row,rgb,z = warp_trial(model,g,q,width,batch)
        rows[key] = row
        name = f'warp{width}'
        start = time.perf_counter()
        resized = resize(g,rgb,z)
        row['resize_ms'] = (time.perf_counter()-start)*1000/len(q)
        if name not in frames:
            frames[name] = resized
        else:
            row['cross_batch_z_mae_mm'] = float(np.abs(resized[1].astype(float)-frames[name][1]).mean())
        print(key,row,flush=True)
    direct = {}
    if not smoke:
        for width in (256,512,g.width):
            name = f'direct{width}'
            rows[name], direct[name] = direct_trial(model,g,q,width)
            print(name,rows[name],flush=True)
    report['quality'] = quality(frames, live, sensors, weights, g, direct)
    return report


def direct_trial(model,g,q,width):
    # Timed from GPU-resident poses through the standard 192x817 CPU cache.
    height = g.height if width==g.width else width*3//4
    cam = WarpCamera(copy(model),g,width,height,32)
    pose = wp.to_torch(cam.d.qpos)
    chunks = torch.tensor(q,dtype=pose.dtype,device=pose.device).split(32)
    geometry = g.describe()

    def run():
        outputs = []
        for chunk in chunks:
            pose.copy_(chunk)
            cam.render()
            rgb,z = cam.tensors()
            if width!=g.width:
                size = (g.height,g.width)
                rgb = F.interpolate(rgb.permute(0,3,1,2).float(),size,mode='bilinear',align_corners=False)
                rgb = rgb.round().byte().permute(0,2,3,1)
                z = F.interpolate(z[:,None],size,mode='nearest-exact')[:,0]
            mm = (z*1000).round().clamp_(0,65535).to(torch.uint16)
            for a,b in zip(rgb.split(16),mm.split(16),strict=True):
                outputs.append(encode(a,visible_batch(b,geometry),geometry,dense=True))
        return torch.cat(outputs)

    run()
    torch.cuda.synchronize()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        x = run()
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start)/len(q))
    return dict(cache_ms=float(np.median(times)),samples_ms=times,vram_mib=used()),x.cuda()


def quality(frames, live, sensors, weights, g, direct):
    policy = load_dense(io.BytesIO(weights))
    h = history_indices(torch.zeros(len(live),dtype=torch.long)).cuda()
    motors = policy.motor_tokens(sensors)[h]
    def commands(x):
        images = policy.image_tokens(x)
        return torch.cat([policy.decode(images[i],m) for i,m in zip(h.split(16),motors.split(16),strict=True)])[:,4,JOINTS]
    live_action = commands(live)
    result = {}
    for name,(rgb,z) in frames.items():
        def extract():
            return torch.cat([encode(rgb[i:i+16],visible_batch(z[i:i+16],g.describe()),g.describe(),dense=True)
                              for i in range(0,len(z),16)]).cuda()
        extract()
        torch.cuda.synchronize()
        start = time.perf_counter()
        x = extract()
        torch.cuda.synchronize()
        encode_ms = (time.perf_counter()-start)*1000/len(z)
        action = commands(x)
        if not result:
            ref,ref_action,ref_rgb,ref_z = x,action,rgb,z
        def cosine(a,b):
            return F.cosine_similarity(a.float(),b.float(),dim=-1).mean().item()
        dz = np.abs(z.astype('f')-ref_z)
        result[name] = dict(encode_ms=encode_ms, dino_cos=cosine(x[:,:,:384],ref[:,:,:384]),defm_cos=cosine(x[:,:,384:768],ref[:,:,384:768]),
                            rgb_mae=float(np.abs(rgb.astype('f')-ref_rgb).mean()),z_median_mm=float(np.median(dz)),
                            z_within_10mm=float((dz<=10).mean()), zero_depth=float((z==0).mean()),
                            change_mrad=(action-ref_action).abs().mean().item()*1000,
                            vs_live_mrad=(action-live_action).abs().mean().item()*1000)
    for name,x in direct.items():
        action = commands(x)
        result[name] = dict(dino_cos=cosine(x[:,:,:384],ref[:,:,:384]),
                            defm_cos=cosine(x[:,:,384:768],ref[:,:,384:768]),
                            change_mrad=(action-ref_action).abs().mean().item()*1000,
                            vs_live_mrad=(action-live_action).abs().mean().item()*1000)
    return result
