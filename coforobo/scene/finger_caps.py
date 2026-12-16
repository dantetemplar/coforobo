"""Experimental inscribed colliders for distal Dex3 pads. Not an archive default."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from coforobo.scene.tool_geometry import contact_options, pieces

# Body-local normals of the small contact regions on the left glove.
NORMALS = {'thumb_2': (.994665, -.102568, .01104), 'index_1': (.527357, -.842194, -.11226),
           'middle_1': (.428, -.899, .091)}
CUT = .000060


@dataclass(frozen=True)
class Cap:
    hull: np.ndarray
    centers: np.ndarray
    radii: np.ndarray


@lru_cache(maxsize=12)
def fit(digit: str, radius_mm: float) -> Cap:
    """Clip a shallow cap; place spheres *inside* the original convex hull.

    Never move the wooden handle or add material outside the existing finger.
    Edge intersections preserve the rest of the original collider exactly.
    """
    if not .25 <= radius_mm <= 2.5:
        raise ValueError('Out of range pad radius')
    p = pieces(f'left_hand_{digit}_link')[3]
    hull = ConvexHull(p)
    axis = np.array(NORMALS[digit])
    axis /= np.linalg.norm(axis)
    height = p @ axis
    height -= height.max()-CUT
    edges = hull.simplices[:, [[0,1],[1,2],[2,0]]].reshape(-1,2)
    i,j = np.unique(np.sort(edges,axis=1),axis=0).T
    cross = height[i]*height[j] < 0
    i,j = i[cross], j[cross]
    cut = p[i]+(p[j]-p[i])*(height[i]/(height[i]-height[j]))[:,None]
    kept = np.vstack((p[height<=0],cut))
    kept = kept[ConvexHull(kept).vertices]
    normals,offset = hull.equations[:,:3],hull.equations[:,3]
    centers, radii = [], []
    for k in np.flatnonzero(height>0):
        n = normals[(hull.simplices==k).any(axis=1)].mean(axis=0)
        n /= np.linalg.norm(n)
        center = p[k]-radius_mm*.001*n
        radius = -(normals @ center + offset).max()
        if radius>0 and center @ axis + radius > (kept @ axis).max():
            centers.append(center)
            radii.append(radius)
    if not radii:
        raise ValueError('Empty contact cap')
    return Cap(kept,np.stack(centers),np.array(radii))


def segments(cap: Cap):
    """Bridge adjacent sites along the thumb. Both end balls must fit the hull."""
    used = set()
    for i,point in enumerate(cap.centers):
        delta = (cap.centers-point)*1000
        adjacent = np.flatnonzero((delta[:,1]>.5) & (delta[:,1]<1.4) & (abs(delta[:,2])<.15))
        for j in adjacent:
            used.update((i,j))
            yield point,cap.centers[j],min(cap.radii[i],cap.radii[j])
    for i,point in enumerate(cap.centers):
        if i not in used:
            yield point,None,cap.radii[i]


def install(spec: mj.MjSpec, digits: tuple[str,...], radius_mm: float, capsules: bool=False) -> None:
    for digit in digits:
        cap = fit(digit,radius_mm)
        link = f'left_hand_{digit}_link'
        key = f'shell_{link}_3'
        body = spec.body(link)
        original = spec.geom(key)
        options = contact_options(original)
        spec.mesh(key).uservert = cap.hull.ravel().tolist()
        shapes = segments(cap) if capsules and digit=='thumb_2' else (
            (center,None,r) for center,r in zip(cap.centers,cap.radii,strict=True))
        for k,(center,end,radius) in enumerate(shapes):
            geom = body.add_geom(name=f'{key}_cap_{k}', type=mj.mjtGeom.mjGEOM_SPHERE,
                                 pos=center,size=[radius,0.,0.],density=0.,group=3,rgba=[0.,0.,0.,0.],**options)
            if end is not None:
                geom.type = mj.mjtGeom.mjGEOM_CAPSULE
                geom.pos[:] = 0.
                geom.fromto[:] = np.r_[center,end]
