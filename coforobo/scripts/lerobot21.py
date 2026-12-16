"""Convert verified Coforobo stereo or RGB-D training caches to LeRobot v2.1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.control.proprio import JOINTS
from coforobo.lerobot21 import Writer
from coforobo.util import digest


def convert(inputs: list[Path],dest: Path):
    if dest.exists():
        raise FileExistsError(dest)
    files = sorted({p.resolve() for root in inputs for p in root.rglob('data.npz')
                    if (p.parent/'ready.json').is_file() or (p.parent/'info.json').is_file()})
    if not files:
        raise ValueError('No verified training caches found')
    writer = Writer(dest)
    for path in files:
        folder = path.parent
        metadata = folder/'ready.json'
        if not metadata.is_file():
            metadata = folder/'info.json'
        info = json.loads(metadata.read_text())
        sha = digest(path)
        if sha!=info.get('sha256',info.get('data_sha256')):
            raise ValueError(f'Checksum mismatch: {path}')
        if tuple(info.get('sensor_order',JOINTS))!=tuple(JOINTS):
            raise ValueError(f'Unexpected joint order: {path}')
        with np.load(path,allow_pickle=False) as data:
            rgbd = 'rgb_jpeg' in data
            buf = data['rgb_jpeg' if rgbd else 'jpeg']
            offsets = data['rgb_offset' if rgbd else 'offset']
            if offsets[0]!=0 or offsets[-1]!=len(buf) or np.any(np.diff(offsets)<=0):
                raise ValueError(f'Invalid image offsets: {path}')
            frames = [buf[a:b] for a,b in zip(offsets[:-1],offsets[1:],strict=True)]
            if rgbd:
                np.testing.assert_array_equal(data['frame_tick'],np.arange(len(frames))*100)
            writer.add(data,data['desired'],frames,int(data['lag']),int(data['rgb_lag']),info['actuator_order'],
                       depth=data['depth_mm'] if rgbd else None,
                       source=dict(cache_sha256=sha,seed=info.get('seed'),audit=info.get('audit'),name=folder.name))
        print(writer.episodes,writer.frames,path,flush=True)
    writer.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('inputs',type=Path,nargs='+')
    args = parser.parse_args()
    convert(args.inputs,args.dest)


if __name__=='__main__':
    main()
