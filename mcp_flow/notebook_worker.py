"""Executed only inside bubblewrap. A cell sees copies of observations, not the simulator."""
import ast
import base64
import contextlib
import io
import json
import math
import sys
import traceback
from pathlib import Path

sys.path.insert(0, '/pkgs')
import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)


def show(image):
    """Display an RGB image, a grayscale image, a boolean mask or a scalar field."""
    a = np.asarray(image.convert('RGB') if isinstance(image, Image.Image) else image)
    if a.ndim == 2:
        if a.dtype == bool:
            a = a.astype('uint8') * 255
        elif a.dtype != np.uint8:
            valid = np.isfinite(a)
            values = a[valid].astype(float)
            scaled = np.zeros(a.shape, np.uint8)
            if values.size:
                scaled[valid] = np.rint(255 * (values - values.min()) / max(np.ptp(values), 1e-12))
            a = scaled
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 or not a.size:
        raise ValueError('show expects RGB uint8, 2D data/mask or a PIL image')
    h, w = a.shape[:2]
    if max(h, w) > 8192 or sum(len(item[2]) for item in images) + a.nbytes * 4 // 3 > 28 * 1024**2:
        raise ValueError('Image output too large; crop or resize before show()')
    images.append((h, w, base64.b64encode(a.tobytes()).decode('ascii')))


def bind_frame(ns, obs):
    with np.load('/input/frame.npz', allow_pickle=False) as frame:
        ns.update(frame)
    camera = obs['camera']
    matrices = np.asarray(camera['P_mm']).reshape(-1, 3, 4)
    tiles = {}
    if camera['view'] == 'collage':
        w, h = camera['tile_wh']
        for i, name in enumerate(camera['panels']):
            y, x = i // 2 * h, i % 2 * w
            tiles[name] = ns['rgb'][y:y+h, x:x+w]
    def panel(name):
        if name not in tiles:
            raise ValueError('Select camera(view="collage") and use top, overview, side or end')
        return matrices[camera['panels'].index(name)]

    def raw(px, shown):
        px = np.asarray(px, dtype=float)
        return (px + .5) / obs['collage_scale'] - .5 if shown else px

    def top_xy(uv, *, shown=False):
        p = panel('top')
        return (raw(uv, shown) - p[:2, 3]) @ np.linalg.inv(p[:2, :2]).T

    def side_z(v, *, shown=False):
        p = panel('side')
        return (raw(v, shown) - p[1, 3]) / p[1, 2]

    def project(name, points, *, z=None, shown=False):
        p = panel(name)
        xyz = np.asarray(points, dtype=float)
        if z is not None:
            xyz = np.concatenate((xyz, np.full((*xyz.shape[:-1], 1), z)), axis=-1)
        q = xyz @ p[:, :3].T + p[:, 3]
        uv = q[..., :2] / q[..., 2:3]
        return (uv + .5) * obs['collage_scale'] - .5 if shown else uv

    ns.update(top_xy=top_xy, side_z=side_z, project=project,
              gt=obs.get('oracle'), obs=obs, camera=camera, tiles=tiles, Ps=matrices, P=matrices[0] if len(matrices) else None,
              left=ns['stereo'][0], right=ns['stereo'][1], mat_z=camera['mat_center_top_mm'][2],
              show=show, display=show, np=np, cv2=cv2, math=math, Image=Image)


def run_cell(ns, code, number):
    filename = f'<compute {number}>'
    tree = ast.parse(code, filename)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, filename, 'exec'), ns)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), filename, 'eval'), ns)
        if value is not None:
            ns['_'] = value
            if isinstance(value, Image.Image):
                show(value)
            else:
                print(repr(value))


def main():
    ns = {'__name__': '__main__'}
    for _ in sys.stdin:
        request = json.loads(Path('/input/cell.json').read_text())
        bind_frame(ns, request['obs'])
        images.clear()
        output = io.StringIO()
        error = None
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                run_cell(ns, request['code'], request['cell'])
            except BaseException:
                error = traceback.format_exc()[-8192:]
        text = output.getvalue()
        if len(text) > 65536:
            text = text[:32768] + '\n[truncated]\n' + text[-32768:]
        print(json.dumps(dict(stdout=text, error=error, images=images)), flush=True)


if __name__ == '__main__':
    images = []
    main()
