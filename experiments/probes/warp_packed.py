"""Backport #2076 + #2057 to our pinned guarded/flat 4.1 overlay, never site-packages.

#2057's merge tree already includes #2076. Only transplant its dispatch, scratch
and queue code; keep 4.1 mesh topology, heightfields, material law and #1846
contact normals. Source slices are 1-based inclusive and SHA-256 pinned.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

from coforobo.packed_ccd import PACKED
from experiments.probes.warp_epa import CONVEX, FILE, FLAT_HASH, NORMAL_FILES, STOP_HASHES, _verify

COMMIT = 'a5655d637e31288a2c5253feccf81ae7d707eb3f'
CORE = 'mujoco_warp/_src/collision_core.py'
SOURCE = {CONVEX:'a6c995b6358695fa1753dd3dedb6169d70511fb7422699fcc4804a0a97b9a097',
          CORE:'9ecd38d40fb1f141c0ec32c20ae0a17be8a9a1333b02c521a5409e64e2e2f1ed'}
BASE_CORE = '562e5dd48b4fd959b6f1c87d56c2cbb2758b29213b82221cd2219a54abef990e'


def _get(name,cache):
    if cache:
        data = (cache/Path(name).name).read_bytes()
    else:
        url = f'https://raw.githubusercontent.com/google-deepmind/mujoco_warp/{COMMIT}/{name}'
        with urllib.request.urlopen(url,timeout=45) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest()!=SOURCE[name]:
        raise ValueError(f'Unexpected upstream source: {name}')
    return data.decode().splitlines(keepends=True)


def _adapt(old,up,core):
    # Use the old heightfield kernel and local contact law. Reuse 4.1 sizing of
    # mesh polygons and drop post-4.1 hull adjacency / material mixing inputs.
    skip = ('mesh_hull','mesh_graphvert','geom.hull','geom.graphvert','opt_fricmix','opt_solmix',
            'm.opt.fricmix','m.opt.solmix')
    out = list(old[:753])
    out.insert(19,'from mujoco_warp._src.collision_core import sap_binary_search\n'
                  'from mujoco_warp._src.collision_gjk import GJKResult\n'
                  'from mujoco_warp._src.collision_gjk import ConvexContact\n')
    out.extend(line for line in core[102:150] if not any(t in line for t in skip))
    out.extend(core[1005:1034])
    # The same flat-face branch must run on both single-stage and split paths.
    flat = ''.join(old[845:913])
    gjk = ''.join(old[913:924])
    unpack = ('    dist = contact.dist\n    w1 = contact.x1\n    w2 = contact.x2\n'
              '    normal = contact.normal\n    ncollision = int(1)\n')
    overrides = {
        849:(849,'  normal: wp.vec3,\n'),
        896:(904,'  frame = make_frame(normal)\n'),
        1039:(1049,flat+gjk+unpack),
        1156:(1156,'      normal,\n'),
        1586:(1596,flat.replace('use_multiccd','pair_multiccd')+gjk+unpack),
        # EPA needs the original simplex distance even when the contact is
        # not yet defined. For shallow MultiCCD keep the inflated witnesses.
        1622:(1624,'        epa_dist_out[qid] = wp.where(needs_epa, gjk_result.dist, dist)\n'
                  '        epa_x1_out[qid] = wp.where(needs_epa, gjk_result.x1, w1)\n'
                  '        epa_x2_out[qid] = wp.where(needs_epa, gjk_result.x2, w2)\n'
                  '        epa_normal_out[qid] = normal\n'),
        1655:(1658,'    frame = make_frame(normal)\n'),
        2095:(2095,'    normal = epa_normal_in[qid]\n    dist = gjk_result.dist\n'),
        2185:(2185,'      normal,\n'),
        2601:(2613,''.join(old[1310:1351])),
    }
    # #1846: use the normal supplied by the stage finding the distance, including
    # multicontact clipping; never normalize a tiny difference of witnesses.
    for first,last,row in ((1061,1078,'row'),(2108,2125,'slot')):
        phase = ''.join(old[938:958]).replace('[ccdid]',f'[{row}]')
        overrides[first] = (last,phase+'      dist = contact.dist\n      normal = contact.normal\n'
                            '      w1 = contact.x1\n      w2 = contact.x2\n      multiccd_idx = contact.face\n')
    for first,last,row in ((1115,1137,'row'),(2144,2166,'slot')):
        call = ''.join(old[1011:1036]).replace('ccdid',row).replace('contact.normal','normal')
        overrides[first] = (last,call.replace('contact.x1','w1').replace('contact.x2','w2'))
    # Stage 2 has no local contact until EPA runs; initialize for Warp SSA.
    overrides[2107] = (2107,'    contact = ConvexContact()\n    if run_epa:\n')
    i = 780
    while i<=len(up):
        if i in overrides:
            i,replacement = overrides[i]
            out.append(replacement)
        else:
            line = up[i-1]
            if not any(t in line for t in skip):
                if 'if dist >= gap and not is_collision_sensor:' in line:
                    line = line.replace('dist >= gap and not is_collision_sensor',
                                        'dist == FLOAT_MAX or (dist >= gap and not is_collision_sensor)')
                if 'if (dist >= gap and not is_collision_sensor) or ncollision' in line:
                    line = line.replace('if (dist','if dist == FLOAT_MAX or (dist')
                out.append(line)
                if 'epa_x2' in line and i!=2030:
                    out.append(line.replace('epa_x2','epa_normal'))
        i += 1
    return ''.join(out)


def build(base: Path,dest: Path,cache: Path|None=None):
    if dest.exists() or base.resolve() in dest.resolve().parents:
        raise ValueError('Use a new sibling directory for the candidate')
    for file,digest in {**NORMAL_FILES,FILE:STOP_HASHES['guarded'],CONVEX:FLAT_HASH,CORE:BASE_CORE}.items():
        _verify(base/file,digest)
    core = _get(CORE,cache)
    source = _adapt((base/CONVEX).read_text().splitlines(keepends=True),_get(CONVEX,cache),core)
    fields = ''.join(core[919:933])+'  epa_normal: wp.array = None\n'
    context = (base/CORE).read_text().splitlines(keepends=True)
    context.insert(527,fields)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'overlay'
        shutil.copytree(base,stage,ignore=shutil.ignore_patterns('__pycache__'))
        for file,data in ((CONVEX,source),(CORE,''.join(context))):
            compile(data,file,'exec')
            (stage/file).write_text(data)
            _verify(stage/file,PACKED[Path(file).stem])
            print(file,hashlib.sha256(data.encode()).hexdigest())
        stage.rename(dest)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--cache',type=Path)
    args = p.parse_args()
    build(args.base,args.dest,args.cache)
