"""Per-world physical loads at 1 kHz from elliptic solver constraints."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from coforobo.scene.tool_geometry import group

if TYPE_CHECKING:
    wp: Any = None
else:
    import warp as wp


@wp.kernel
def _loads(n: wp.array[int], worlds: wp.array[int], geoms: wp.array[wp.vec2i], address: wp.array2d[int],
           force: wp.array2d[float], distance: wp.array[float], lookup: wp.array2d[int],
           result: wp.array2d[float], penetration: wp.array2d[float]):
    i = wp.tid()
    if i>=n[0]:
        return
    a,b = geoms[i][0],geoms[i][1]
    if a<0 or b<0:
        return
    j = lookup[a,b]
    w = worlds[i]
    if j==20:
        wp.atomic_add(result,w,j,1.0)
        return
    if j<0 or address[i,0]<0:
        return
    wp.atomic_add(result,w,j,wp.max(0.0,force[w,address[i,0]]))
    if j>=13:
        wp.atomic_max(penetration,w,j-13,-distance[i])


def channels(m):
    # Same contact whitelist and digit order as BareCell.contacts, independent of phase.
    roles = []
    for i in range(m.ngeom):
        body = m.body(int(m.geom_bodyid[i])).name
        name = group(m.geom(i).name)
        if body.endswith('_ankle_pitch_link'):
            name = 'foot'
        if body in ('left_hand_thumb_2_link','left_hand_middle_1_link','left_hand_index_1_link'):
            name = body.split('_')[2]
        if body=='right_hand_mount':
            name = 'palm'
        elif body.startswith('right_hand_') and body.endswith('_link') and name!='finger_pad':
            name = 'right_'+body.split('_')[2]
        roles.append(name)
    import mujoco as mj
    lookup = np.full((m.ngeom,m.ngeom),20,dtype=np.int32)
    pairs = [('handle',f) for f in ('thumb','middle','index')]+[
        ('basket_base','fork'),('basket_base','fork_b'),('cap','finger_pad'),('mat','basket_base'),
        ('mat','handle'),('mat','tamper_base')]+[('tamper_knob',f) for f in
        ('right_thumb','right_middle','right_index','palm')]+[('tamper_base',f'bed_{i}') for i in range(7)]
    rules = {frozenset(pair):i for i,pair in enumerate(pairs)}
    rules[frozenset(('finger_pad','tamper_knob'))] = 11
    for a,x in enumerate(roles):
        for b,y in enumerate(roles):
            if ((x=='foot' and m.geom_type[b]==mj.mjtGeom.mjGEOM_PLANE) or
                    (y=='foot' and m.geom_type[a]==mj.mjtGeom.mjGEOM_PLANE)):
                lookup[a,b] = -1
            else:
                lookup[a,b] = rules.get(frozenset((x,y)),20)
    if not set(range(21))<=set(np.unique(lookup)):
        raise ValueError('Missing physical interface')
    return lookup


class Contacts:
    def __init__(self,sim):
        self.d = sim.wp_data
        self.lookup = wp.array(channels(sim.mj_model),dtype=int,device=sim.wp_device)
        self.result = wp.zeros((sim.num_envs,21),dtype=float,device=sim.wp_device)
        self.penetration = wp.zeros((sim.num_envs,7),dtype=float,device=sim.wp_device)
        self.loads = wp.to_torch(self.result)
        self.depth = wp.to_torch(self.penetration)
        wp.load_module(device=sim.wp_device)

    def read(self):
        self.result.zero_()
        self.penetration.zero_()
        d = self.d
        c = d.contact
        wp.launch(_loads,d.naconmax,inputs=[d.nacon,c.worldid,c.geom,c.efc_address,d.efc.force,c.dist,
                                           self.lookup,self.result,self.penetration])
