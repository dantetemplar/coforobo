"""Offline cylinder/box overlap checks for the 58 mm tamper and segmented rim."""
from __future__ import annotations

from itertools import product

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

_CORNERS = np.array(list(product((-1.,1.),repeat=3)))
_EDGES = [(i,i^bit) for i in range(8) for bit in (1,2,4) if not i&bit]


def clearance(cylinder,box,radius,half_height,half_size):
    """Clip a box to the finite cylinder slab, then test its projected polygon.

    Input poses are xyz+wxyz, dimensions in metres. Axial and radial gaps are
    separate feasibility tests, not a 3-D signed distance or a contact force.
    """
    c,b = Rotation.from_quat(np.stack((cylinder[3:],box[3:])),scalar_first=True).as_matrix()
    corners = (_CORNERS*half_size@b.T + (box[:3]-cylinder[:3]))@c
    z = corners[:,2]
    axial = max(z.min()-half_height,-half_height-z.max())
    if axial>0:
        return dict(axial_um=float(axial*1e6),radial_um=None,overlap=False)
    vertices = list(corners[np.abs(z)<=half_height,:2])
    for i,j in _EDGES:
        for plane in (-half_height,half_height):
            if (z[i]-plane)*(z[j]-plane)<0:
                t = (plane-z[i])/(z[j]-z[i])
                vertices.append(corners[i,:2]+t*(corners[j,:2]-corners[i,:2]))
    points = np.array(vertices)
    angles = np.sort(np.arctan2(points[:,1],points[:,0]))
    if np.diff(np.r_[angles,angles[0]+2*np.pi]).max()<=np.pi:
        # The projected polygon contains the axis.
        nearest = 0.
    else:
        # Every hull edge occurs among the chords. Interior chords cannot
        # beat the hull boundary for an external point. Include singletons.
        i,j = np.triu_indices(len(points))
        start = points[i]
        v = points[j]-start
        length2 = (v*v).sum(axis=1)
        t = np.divide(-(start*v).sum(axis=1),length2,out=np.zeros_like(length2),where=length2>0)
        nearest = np.linalg.norm(start+v*t.clip(0,1)[:,None],axis=1).min()
    radial = nearest-radius
    return dict(axial_um=float(axial*1e6),radial_um=float(radial*1e6),overlap=bool(axial<0 and radial<0))


def rim_report(m,d):
    """Inspect pre-integration transforms only. Never feed pose data to a policy."""
    base = m.geom('tamper_base').id
    rim = [i for i in range(m.ngeom) if m.geom(i).name=='rim' or m.geom(i).name.startswith('rim_')]
    if (m.geom_type[base]!=mj.mjtGeom.mjGEOM_CYLINDER or not rim or
            not np.all(m.geom_type[rim]==mj.mjtGeom.mjGEOM_BOX)):
        raise ValueError('Expected cylindrical foot and box rim segments')
    foot = np.r_[d.geom_xpos[base],d.geom_xquat[base]]
    basket = d.body('basket')
    frame = Rotation.from_quat(basket.xquat,scalar_first=True).inv()
    axis = Rotation.from_quat(foot[3:],scalar_first=True).as_matrix()[:,2]
    radius,height = m.geom_size[base,:2]
    bottom = frame.apply(foot[:3]-height*axis-basket.xpos)
    tilt = np.degrees(np.arccos(np.clip(frame.apply(axis)[2],-1,1)))
    distances = {g:mj.mj_geomDistance(m,d,base,g,.1,None) for g in rim}
    closest = min(rim,key=lambda g:distances[g])
    contacts = {}
    for i,point in enumerate(d.contact):
        if base not in point.geom:
            continue
        g = int(point.geom[0] if point.geom[1]==base else point.geom[1])
        if g not in distances:
            continue
        force = np.zeros(6)
        if point.efc_address>=0:
            mj.mj_contactForce(m,d,i,force)
        contacts.setdefault(g,[]).append(dict(distance_um=float(point.dist*1e6),load_n=float(force[0])))
    segments = []
    for g in rim:
        box = np.r_[d.geom_xpos[g],d.geom_xquat[g]]
        check = clearance(foot,box,radius,height,m.geom_size[g])
        if g==closest or g in contacts or check['overlap'] or distances[g]<0:
            segments.append(dict(name=m.geom(g).name,native_um=distances[g]*1e6,contacts=contacts.get(g,[]),
                                 box_pose=box.tolist(),**check))
    return dict(foot_pose=foot.tolist(),bottom_mm=(bottom*1000).tolist(),
                offset_mm=float(np.linalg.norm(bottom[:2])*1000),tilt_deg=float(tilt),segments=segments)
