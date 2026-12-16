"""Build a hash-checked, opt-in collision overlay, never patch site-packages.

PR #1982 keeps 4.1's positional scratch buffer names in callers. The optional
#1846 backport also updates the convex and flex callers for ConvexContact.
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


# The November rebase predates speculative contacts, which 4.1 lacks. Also
# apply the subsequent unit-normal / failed EPA sensor correction, but not
# unrelated main-branch changes from the December merges.
NORMAL_COMMITS = (
    ('01eb45d02b457683de08e4d03db24c80dfc106b7','5e4901c1a66f6caf64816fd726dcf038fe227f94'),
    ('4e8ddc7b62bc8afbf6fab3aa2cc92436c6ccd111','f164a9635b2271d2059977a2818d4fe079c733b1'),
)
NORMAL_FILES = {
    FILE:'6e222e6d6edfeae103863b29de323188f0b0fc739ad149a75d99212043a5960a',
    'mujoco_warp/_src/collision_convex.py':'fb0b0222ba8f3a009103dc6a533f38b59e69ca0c2b7e40fb51771b3514760c99',
    'mujoco_warp/_src/collision_flex.py':'f0539378641be8e9ff5ea0f771119ca84e084b2d23499a24a95cfdfd77d41d8c',
}


CONVEX = 'mujoco_warp/_src/collision_convex.py'
FLAT_HASH = '69bb4732c02185d35de5deae7080ccf0ba0c615619f6279912ca5ef195e55412'


def flat_face(path):
    """Use native Warp plane/cylinder geometry strictly inside a box face.

    Conservatively bound the full cylinder by its circumscribed sphere. Leave
    edge contacts, sensors, margins and single-contact configurations to CCD.
    Material parameters, gap filtering and solver writes are the original ones.
    """
    _verify(path,NORMAL_FILES[CONVEX])
    code = path.read_text()
    marker = 'from mujoco_warp._src.collision_primitive import Geom'
    code = code.replace(marker,'from mujoco_warp._src.collision_primitive_core import plane_cylinder\n'+marker)
    start = code.index('  def eval_ccd_write_contact(')
    check = code.index('    needs_epa, contact, gjk_result, geom1, geom2 = gjk_phase(',start)
    write = code[code.index('    condim, friction, solref, solreffriction, solimp, adhesion = contact_material_params(',check):
                 code.index('  # runs convex collision on a set',check)].rstrip()
    write = write.replace('make_frame(normal)','make_frame(-plane_n)').replace('range(ncollision)','range(4)')
    write = write.replace('dists[i] + margin','plane_d[i]').replace('0.5 * (witness1[i] + witness2[i]) + origin',
                                                                 'plane_p[i] + origin')
    branch = '''    if wp.static(use_multiccd and geomtype1 == GeomType.CYLINDER and geomtype2 == GeomType.BOX):
      # An exterior cylinder whose entire projection fits on one box face
      # cannot contact the face edges. Use the existing analytic plane manifold.
      if not is_collision_sensor and margin == 0.0 and gap == 0.0:
        extent = wp.sqrt(geom1.size[0] * geom1.size[0] + geom1.size[1] * geom1.size[1])
        local = wp.transpose(geom2.rot) @ (-geom2.pos)
        space = geom2.size - wp.abs(local)
        for axis in range(3):
          if space[axis] < 0.0 and space[(axis + 1) % 3] > extent and space[(axis + 2) % 3] > extent:
            outward = wp.where(local[axis] > 0.0, geom2.rot[:, axis], -geom2.rot[:, axis])
            plane = geom2.pos + outward * geom2.size[axis]
            plane_d, plane_p, plane_n = plane_cylinder(outward, plane, geom1.pos, geom1.rot, geom1.size[0], geom1.size[1])
'''
    branch += '\n'.join('        '+line if line else '' for line in write.splitlines())+'\n            return\n'
    path.write_text(code[:check]+branch+code[check:])
    _verify(path,FLAT_HASH)


STOP_HASHES = {
    'face':'2d3fde6140bfe5c3accf2c0496b2de87bdcdf6cd3979685e7a51be8c1e7086ad',
    'best':'9ea796182ec8a6f53583757fdeaee29e47d9c577ade9ea44e4605284a93cbeb3',
    'certified':'e91cad547cd5b39003e32d007246496668965e8362536d6fee2450276b11742a',
    'guarded':'3159fd972d8ee9edbcb365da3d153ca39a00ae6e95815fce49e216fbf957c2e4',
}


def _stopping_rule(path,rule):
    """Select an isolated termination variant in the verified normals backport.

    'face' is the upstream review suggestion. 'best' retains the global depth
    bound and iteration count but remembers the face that supplied the bound.
    EPA appends faces, so their normals and vertex IDs survive deletion flags.
    'certified' adds a GJK containment check to 'best'. 'guarded' also checks
    the two support extrema when the EPA seed is a triangle.
    """
    code = path.read_text()
    old = '''    upper = wp.min(upper, wp.dot(face_normal, w))

    if upper - lower < epsilon:
      break'''
    if rule=='face':
        replacement = '''    upper_k = wp.dot(face_normal, w)
    upper = wp.min(upper, upper_k)

    if lower >= 0.0 and upper_k - lower < epsilon:
      break'''
    else:
        code = code.replace('  upper = FLOAT_MAX\n  idx = int(-1)',
                            '  upper = FLOAT_MAX\n  best_idx = int(-1)\n  idx = int(-1)')
        replacement = '''    upper_k = wp.dot(face_normal, w)
    if upper_k < upper:
      upper = upper_k
      best_idx = idx

    if upper - lower < epsilon:
      if upper_k - lower >= epsilon:
        idx = best_idx
      break'''
    if code.count(old)!=1:
        raise ValueError('Unexpected EPA convergence code')
    code = code.replace(old,replacement)
    if rule in ('certified','guarded'):
        # Separate GJK experiment. Retain the stock rejection of separated
        # pairs and require a strict tetrahedron test before invoking EPA.
        guard = '''  # no penetration depth to recover
  if result.dist > tolerance or result.dim < 2 or result.separated:'''
        if code.count(guard)!=1:
            raise ValueError('Unexpected GJK exit')
        code = code.replace(guard,'''  # A non-separating GJK triangle alone cannot establish penetration.
  # Require a fourth Minkowski support point enclosing the origin.
  certified = bool(False)
  if result.dim == 3 and not result.separated and result.dist > tolerance:
    a = result.simplex[0]
    b = result.simplex[1]
    c = result.simplex[2]
    n = wp.cross(b - a, c - a)
    if wp.length_sq(n) > MINVAL2:
      direction = wp.normalize(wp.where(wp.dot(n, a) > 0.0, -n, n))
      v = support(geom1, geomtype1, direction).point - support(geom2, geomtype2, -direction).point
      certified = _test_tetra(a, b, c, v)

  # no penetration depth to recover
  if (result.dist > tolerance and not certified) or result.dim < 2 or result.separated:''')
    if rule=='guarded':
        marker = '  # check that v4 is not contained in the 2-simplex'
        if code.count(marker)!=1:
            raise ValueError('Unexpected EPA triangle initialization')
        code = code.replace(marker,'''  # The two support points bound every projection onto the triangle normal.
  # If both lie strictly on one side, the origin is outside the Minkowski sum.
  if wp.dot(n, v4) > 0.0 or wp.dot(n, v5) < 0.0:
    pt.status = 5
    return pt

  # check that v4 is not contained in the 2-simplex''')
    path.write_text(code)
    _verify(path,STOP_HASHES[rule])


def _source(commit,file=FILE):
    url = f'https://raw.githubusercontent.com/google-deepmind/mujoco_warp/{commit}/{file}'
    with urllib.request.urlopen(url,timeout=30) as response:
        return response.read().decode().splitlines(keepends=True)


def _verify(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Unexpected collision kernel: {path}')


def _normals(stage):
    for i,(base,head) in enumerate(NORMAL_COMMITS):
        for file in NORMAL_FILES:
            if i and file.endswith('collision_flex.py'):
                continue
            diff = ''.join(difflib.unified_diff(_source(base,file),_source(head,file),'a/'+file,'b/'+file))
            if file==FILE and not i:
                # Read #1982's signed distance and unit face normal directly.
                diff = diff.replace('wp.sqrt(pt.face_norm2[face_idx])','pt.face_dist[face_idx]')
                diff = diff.replace('pt.face_pr[face_idx] / dist','pt.face_normal[face_idx]')
                diff = diff.replace('origin on boundary (objects are not considered penetrating)',
                                    'no starting polytope with volume (e.g. flat support), so there is no depth to recover')
            subprocess.run(['git','apply','-C1','-'],cwd=stage,input=diff,text=True,check=True)
    for file,digest in NORMAL_FILES.items():
        _verify(stage/file,digest)


def build(dest: Path,*,coplanar=False,normals=False,stop=None,flat=False):
    if flat and stop!='guarded':
        raise ValueError('Flat-face variant requires --normals --stop guarded')
    if stop is not None and (not normals or stop not in STOP_HASHES):
        raise ValueError('An experimental EPA stopping rule requires --normals')
    if coplanar and normals:
        raise ValueError('Compare the two experimental overlays separately')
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
        if normals:
            _normals(stage)
            if stop is not None:
                _stopping_rule(stage/FILE,stop)
            if flat:
                flat_face(stage/CONVEX)
        stage.rename(dest)
    print(f'PYTHONPATH={dest.resolve()}:.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--coplanar',action='store_true',help='Also apply the narrow GJK change from PR #2176')
    parser.add_argument('--normals',action='store_true',help='Also backport PR #1846 contact normals')
    parser.add_argument('--stop',choices=tuple(STOP_HASHES),help='Experimental EPA termination variant')
    parser.add_argument('--flat',action='store_true',help='Use analytic cylinder contact inside a box face')
    args = parser.parse_args()
    build(args.dest,coplanar=args.coplanar,normals=args.normals,stop=args.stop,flat=args.flat)
