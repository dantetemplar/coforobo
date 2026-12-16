"""Build a hash-checked, opt-in collision overlay, never patch site-packages.

Only collision_gjk.py changes. The extra PR #1982 edits in other production
files rename positional scratch buffers; 4.1 keeps its own caller names.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.metadata
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

FILE = 'mujoco_warp/_src/collision_gjk.py'
BASE = 'c4d3227521bd3478949d72bd075dad1b8f58a1d048d3699324a866984c18fa58'
PATCHES = {
    1982: ('1105bb643558dbec069656f9ca4ca68f7831d69c', '8ce49c17b249653eb8955d91a804a01f22120309',
           '7270ba8a696550d9683b4a0259ad906819f38814252e17d537eb8a23f31ea6f4'),
    2176: ('479e185c1e2434c7a31fa898085bea6789e4d67f', '03de662d221d97cab38a87b2771489be5ce6a10c',
           'f55641ec4f23c3a4c80045d95388c835d56844a3dfbfa6ef801c9f65b2988e1c'),
}


def _source(commit):
    url = f'https://raw.githubusercontent.com/google-deepmind/mujoco_warp/{commit}/{FILE}'
    with urllib.request.urlopen(url,timeout=30) as response:
        return response.read().decode().splitlines(keepends=True)


def _verify(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Unexpected collision kernel: {path}')


def build(dest: Path,*,coplanar=False):
    dist = importlib.metadata.distribution('mujoco-warp')
    if dist.version!='4.1.0':
        raise ValueError('Expected locked mujoco-warp 4.1.0')
    package = Path(str(dist.locate_file('mujoco_warp')))
    _verify(package/'_src/collision_gjk.py',BASE)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'overlay'
        shutil.copytree(package,stage/'mujoco_warp',ignore=shutil.ignore_patterns('__pycache__'))
        for number in ([1982,2176] if coplanar else [1982]):
            base,head,expected = PATCHES[number]
            diff = difflib.unified_diff(_source(base),_source(head),'a/'+FILE,'b/'+FILE)
            subprocess.run(['git','apply','-'],cwd=stage,input=''.join(diff),text=True,check=True)
            _verify(stage/FILE,expected)
        stage.rename(dest)
    print(f'PYTHONPATH={dest.resolve()}:.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--coplanar',action='store_true',help='Also apply the narrow GJK change from PR #2176')
    args = parser.parse_args()
    build(args.dest,coplanar=args.coplanar)
