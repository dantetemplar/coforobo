"""Add left-camera optical Z to audited H2 stereo episodes, without stereo inference."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2.stereo import COLS, EYES, ROWS

from coforobo.env.bed import DX, FLOOR, POINTS
from coforobo.env.cell import restore_domain
from coforobo.env.press_cell import Station
from coforobo.episode_video import Encoder, video_info
from coforobo.lerobot21 import DEPTH, FPS, LEFT, RIGHT, SIM_DEPTH, STRIDE, _image_stats, video_path
from coforobo.perception.ground_truth import depth_mm
from coforobo.rendering import SurfaceView, falling_grounds
from coforobo.util import digest


class ArchiveSurface(SurfaceView):
    """Geometry at the time the archived stereo JPEGs were made (commit 0c93d76)."""
    def shapes(self,data,capacity):
        if self.fill<=0:
            return
        if capacity<=len(POINTS)+32:
            raise ValueError('Insufficient render capacity for historical coffee')
        basket = data.body('basket')
        r = basket.xmat.reshape(3,3)
        floor,scale = FLOOR,.954
        if self.shallow:
            if self.height.min()>-.0218:
                floor = -.0218
                pos = basket.xpos+r[:,2]*((floor+FLOOR)/2)
                yield mj.mjtGeom.mjGEOM_CYLINDER,pos[None],np.array([[.0267,(floor-FLOOR)/2,0.]]),r,self.colors[:1]
            else:
                scale = .86
        half = np.maximum(0.,(self.height-floor)*.5)
        mask = half>0
        pos = basket.xpos+np.column_stack((POINTS*scale,floor+half)) @ r.T
        size = np.full((len(half),3),DX*.48*min(1.,scale/.954))
        size[:,2] = half
        yield mj.mjtGeom.mjGEOM_BOX,pos[mask],size[mask],r,self.colors[mask]
        if self.fill<1:
            xyz = falling_grounds(data,self.height,self.tick)
            yield mj.mjtGeom.mjGEOM_ELLIPSOID,xyz,np.tile([.001,.001,.0016],(len(xyz),1)),np.eye(3),self.colors[:len(xyz)]


def _index(archive: Path):
    audits = {digest(p):p for p in archive.rglob('audit.json')}
    scenes = {digest(p):p.parent for p in archive.rglob('result.json') if (p.parent/'world.npz').is_file()}
    return audits,scenes


def resolve(archive,records):
    audits,scenes = _index(archive)
    for i,rec in enumerate(records):
        if rec['episode_index']!=i:
            raise ValueError('Unexpected episode order')
        key = rec['source']['audit']
        receipt = json.loads(audits[key].read_text())
        if receipt['steps']!=rec['samples']:
            raise ValueError(f'Length mismatch: {i}')
        inputs = receipt['inputs']
        yield scenes[inputs['result.json']],inputs


def _model(folder,inputs):
    if digest(folder/'world.npz')!=inputs['world.npz']:
        raise ValueError(f'World changed: {folder}')
    if 'initial.json' in inputs:
        if digest(folder/'initial.json')!=inputs['initial.json']:
            raise ValueError(f'Scene changed: {folder}')
        info = json.loads((folder/'initial.json').read_text())
        if info['environment']!='palm-press-2' or info['mujoco']!=mj.__version__:
            raise ValueError(f'Unsupported archived press model: {folder}')
        domain = Station.from_record(info['domain'])
    else:
        domain = restore_domain(json.loads((folder/'result.json').read_text()))
    return domain


def generate(job):
    import cv2
    cv2.setNumThreads(1)
    folder,inputs,rec,length,dest = job
    i = rec['episode_index']
    domain = _model(folder,inputs)
    if (domain.seed,domain.lag_ms,domain.rgb_lag_ms)!=(rec['source']['seed'],rec['lag_ms'],rec['rgb_lag_ms']):
        raise ValueError(f'Domain mismatch for {i}')
    m,_ = domain.build()
    d = mj.MjData(m)
    with np.load(folder/'world.npz',allow_pickle=False) as world:
        poses,dose,fields = world['qpos'],world['dose'],world['fields']
    if (poses.shape!=(rec['samples'],m.nq) or len(dose)!=len(poses) or len(fields)<length
            or length!=len(range(rec['rgb_lag_ms'],len(poses),STRIDE))):
        raise ValueError(f'Invalid exposures: {folder}')
    target = video_path(dest,SIM_DEPTH,i)
    view = ArchiveSurface(mj.Renderer(m,height=ROWS,width=COLS))
    view.renderer.enable_depth_rendering()
    stats = []
    saturated = 0
    try:
        with Encoder(target,(ROWS,COLS,3),FPS,depth=True) as track:
            for j in range(length):
                tick = j*STRIDE
                d.qpos[:] = poses[tick]
                view.set(m,fields[j],dose[tick-1] if tick else 0.,tick)
                mj.mj_forward(m,d)
                view.update_scene(d,camera=EYES[0])
                z = view.render()
                mm = depth_mm(z,m.stat.extent*m.vis.map.zfar)
                saturated += int(np.count_nonzero((mm==65535) & (z>65.535)))
                bgr = np.stack([(mm>0)*255,mm>>8,mm&255],axis=-1).astype('u1')
                track.append(bgr)
                mean,std = cv2.meanStdDev(bgr)
                bounds = np.array([cv2.minMaxLoc(c)[:2] for c in cv2.split(bgr)])
                stats.append(np.column_stack((bounds,mean,std**2+mean**2))[::-1])
        print('verified',i,length,target.stat().st_size,flush=True)
        return _image_stats(stats),inputs['world.npz'],track.digest.hexdigest(),saturated
    finally:
        view.close()


def add_depth(root: Path,archive: Path,dest: Path,workers: int):
    from coforobo.scripts.repack import repack
    info = json.loads((root/'meta/info.json').read_text())
    features = info['features']
    if (info['fps']!=FPS or DEPTH in features or SIM_DEPTH in features or not 1<=workers<=4 or
            any(features[k]['shape']!=[ROWS,COLS,3] or features[k]['dtype']!='video' for k in (LEFT,RIGHT))):
        raise ValueError('Expected original H2 stereo video dataset and 1..4 workers')
    def records(key):
        return [json.loads(row) for row in (root/f'meta/{key}.jsonl').read_text().splitlines()]
    meta,episodes,stats = map(records,('coforobo','episodes','episodes_stats'))
    sources = list(resolve(archive,meta))
    jobs = [(p,inputs,rec,ep['length'],dest) for (p,inputs),rec,ep in zip(sources,meta,episodes,strict=True)]
    dest.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
        results = list(pool.map(generate,jobs))
    for rec,row,(moments,sha,decoded,saturated) in zip(meta,stats,results,strict=True):
        rec.update(depth_source='simulator',depth_camera=EYES[0],depth_unit='mm',depth_axis='optical_z',
                   depth_encoding='h264rgb-lossless-rg16le-bvalid',depth_dtype='uint16',
                   depth_saturated_pixels=saturated,world_sha256=sha,depth_bgr_sha256=decoded)
        row['stats'][DEPTH] = moments
    features[DEPTH] = dict(dtype='video',shape=[ROWS,COLS,3],names=['height','width','channels'],
                           info=video_info(COLS,ROWS,FPS,True))
    info['total_videos'] += len(jobs)
    repack(root,dest,extra=(info,meta,stats),archive=archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--archive',type=Path,default=Path('out/contact_rl'))
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    add_depth(args.source,args.archive,args.dest,args.workers)


if __name__=='__main__':
    main()
