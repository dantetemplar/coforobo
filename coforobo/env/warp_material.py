"""Float64 Warp kernels for the existing loose-column and pressure model.

Fixed edge orientation and gather order: no atomics, no cross-world writes.
Only scratch space is cached; each call uploads the caller's actual bed state.
"""
from functools import lru_cache
from threading import local
from typing import TYPE_CHECKING, Any

import numpy as np

# Warp's kernel DSL overloads array indexing and tid() at compile time.
if TYPE_CHECKING:
    wp: Any = None
else:
    import warp as wp

from coforobo.env.bed import DX, FLOOR, POINTS, RIM, ZONE, A, B

D = wp.float64


@wp.kernel
def _flight(packets: wp.array2d[D], dt: D, gravity: wp.vec3d, previous: wp.vec3d, centre: wp.vec3d,
            prev_rot: wp.mat33d, rotation: wp.mat33d, radius: D, lip: D, level: D):
    i = wp.tid()
    start = wp.vec3d(packets[i,0],packets[i,1],packets[i,2])
    v = wp.vec3d(packets[i,3],packets[i,4],packets[i,5])
    p = start + (v*dt+gravity*(D(0.5)*dt*dt))
    v += gravity*dt
    # 6: still incoming, 7: captured, 8: rim hit, 9..10: deposition XY.
    if packets[i,6] > D(0.0):
        old = wp.transpose(prev_rot)*(start-previous)
        loc = wp.transpose(rotation)*(p-centre)
        dz = old[2]-loc[2]
        if old[2]>=lip and loc[2]<=level and dz>D(0.0):
            f = wp.clamp((old[2]-level)/dz,D(0.0),D(1.0))
            hit = old+(loc-old)*f
            if hit[0]*hit[0]+hit[1]*hit[1] < radius*radius:
                packets[i,7] = D(1.0)
                packets[i,9] = hit[0]
                packets[i,10] = hit[1]
            elif loc[2]<=lip:
                packets[i,6] = D(0.0)
                at_lip = old+(loc-old)*((old[2]-lip)/dz)
                r = wp.sqrt(at_lip[0]*at_lip[0]+at_lip[1]*at_lip[1])
                if r>=radius and r<=D(0.035):
                    packets[i,8] = D(1.0)
                    radial = rotation*wp.vec3d(at_lip[0]/r,at_lip[1]/r,D(0.0))
                    up = wp.vec3d(rotation[0,2],rotation[1,2],rotation[2,2])
                    p = centre + radial*D(0.035) + up*lip
                    v = radial*D(0.24) + up*D(0.12)
    for k in range(3):
        packets[i,k] = p[k]
        packets[i,k+3] = v[k]


def flight(stream, bed, centre, rotation, dt, gravity):
    """Sweep free packets against a moving opening before serial terrain settlement."""
    from coforobo.physics import device_name
    n = len(stream.xyz)
    packets = np.zeros((n,11))
    packets[:,:3],packets[:,3:6],packets[:,6] = stream.xyz,stream.velocity,stream.incoming
    assert stream.last is not None
    with wp.ScopedDevice(device_name()):
        data = wp.array(packets,dtype=D,copy=True)
        wp.launch(_flight,n,inputs=[data,dt,wp.vec3d(*gravity),wp.vec3d(*stream.last),wp.vec3d(*centre),
                  wp.mat33d(*stream.rotation.ravel()),wp.mat33d(*rotation.ravel()),stream.radius,
                  bed.lip,max(bed.lip,float(bed.initial.max()))])
        rows = data.numpy()
        stream.xyz = rows[:,:3].copy()
        stream.velocity = rows[:,3:6].copy()
        stream.incoming = rows[:,6].astype(bool)
        stream.rim_hits += int(rows[:,8].sum())
        remove = (rows[:,7]>0.) & (not bed.bound)
        if remove.any():
            weights = stream.weight[remove]
            bed.deposit(float(weights.sum()),np.average(rows[remove,9:11],axis=0,weights=weights))
        return remove


@wp.kernel
def _flux(h: wp.array2d[D], params: wp.array2d[D], angular: wp.array2d[wp.vec2d],
          points: wp.array[wp.vec2d], edges: wp.array[wp.vec2i], flux: wp.array2d[D], total: wp.array2d[D]):
    w, e = wp.tid()
    a = edges[e][0]
    b = edges[e][1]
    g = wp.vec2d(params[w,0],params[w,1])
    extra = wp.dot(angular[w,a]+angular[w,b],points[b]-points[a])*params[w,2]
    delta = (h[w,a]-wp.dot(points[a],g))-(h[w,b]-wp.dot(points[b],g))+extra
    excess = wp.max(D(0.0),wp.abs(delta)-params[w,3])
    transfer = wp.clamp(D(0.19)*wp.sign(delta)*excess,-D(0.24)*h[w,b],D(0.24)*h[w,a])
    flux[w,e] = transfer
    total[w,e] += wp.abs(transfer)


@wp.kernel
def _gather(h: wp.array2d[D], params: wp.array2d[D], flux: wp.array2d[D], links: wp.array[wp.vec4i],
            rim: wp.array[int], escaped: wp.array2d[D]):
    w, i = wp.tid()
    ids = links[i]
    incoming = D(0.0)
    outgoing = D(0.0)
    for k in range(2):
        if ids[k] >= 0:
            incoming += flux[w,ids[k]]
        if ids[k+2] >= 0:
            outgoing += flux[w,ids[k+2]]
    height = h[w,i]+(incoming-outgoing)
    j = rim[i]
    if j >= 0:
        spill = D(0.22)*wp.max(D(0.0),height+params[w,4]-params[w,5]-D(0.5)*params[w,3])
        height -= spill
        escaped[w,j] += spill
    h[w,i] = height


@wp.kernel
def _compress(h: wp.array2d[D], inputs: wp.array2d[D], cells: wp.array2d[int], count: wp.array[int],
              depth: wp.array2d[D]):
    w, zone = wp.tid()
    initial = inputs[w,zone]
    old = inputs[w,zone+7]
    ceiling = initial-old
    resisting = D(0.0)
    for k in range(count[zone]):
        loose = h[w,cells[zone,k]]
        if loose > ceiling and ceiling > D(0.0):
            ratio = loose/ceiling
            if ratio > D(1.0):
                resisting += inputs[w,28]*(D(900.0)+D(1300.0)*(wp.exp(D(5.0)*(ratio-D(1.0)))-D(1.0)))
    stress = inputs[w,zone+14]
    plastic = D(0.001)*wp.max(stress-resisting/D(count[zone]),D(0.0))/D(6500.0)
    depth[w,zone] = old+wp.min(plastic*initial,D(0.35)*inputs[w,zone+21])


class Transport:
    """One independent field per world. Host arrays are never retained by a graph."""
    def __init__(self, device: str, worlds: int = 1):
        if worlds < 1:
            raise ValueError('Expected positive world count')
        self.device = wp.get_device(device)
        self.worlds = worlds
        n = len(POINTS)
        links = np.full((n,4),-1,dtype=np.int32)
        # Grid construction lists horizontal and vertical edges in that order.
        for e,(a,b) in enumerate(zip(A,B,strict=True)):
            links[b,int(links[b,0]>=0)] = e
            links[a,2+int(links[a,2]>=0)] = e
        if np.count_nonzero(links>=0)!=2*len(A):
            raise ValueError('Invalid grid incidence')
        rim = np.full(n,-1,dtype=np.int32)
        rim[RIM] = np.arange(RIM.sum())
        counts = np.bincount(ZONE)
        cells = np.zeros((7,int(counts.max())),dtype=np.int32)
        for i,k in enumerate(counts):
            cells[i,:k] = np.flatnonzero(ZONE==i)
        with wp.ScopedDevice(self.device):
            self.h = wp.empty((worlds,n),dtype=D)
            self.params = wp.empty((worlds,6),dtype=D)
            self.angular = wp.empty((worlds,n),dtype=wp.vec2d)
            self.flux = wp.empty((worlds,len(A)),dtype=D)
            self.total = wp.empty_like(self.flux)
            self.escaped = wp.empty((worlds,int(RIM.sum())),dtype=D)
            self.points = wp.array(POINTS,dtype=wp.vec2d)
            self.edges = wp.array(np.stack([A,B],1),dtype=wp.vec2i)
            self.links = wp.array(links,dtype=wp.vec4i)
            self.rim = wp.array(rim,dtype=int)
            self.cells = wp.array(cells,dtype=int)
            self.count = wp.array(counts,dtype=int)
            self.inputs = wp.empty((worlds,29),dtype=D)
            self.depth = wp.empty((worlds,7),dtype=D)
            self.graph = None
            if self.device.is_cuda and self.device.is_mempool_enabled:
                wp.load_module(device=self.device)
                with wp.ScopedCapture() as capture:
                    for _ in range(4):
                        self._pass()
                self.graph = capture.graph

    def _pass(self):
        wp.launch(_flux,self.flux.shape,inputs=[self.h,self.params,self.angular,self.points,
                                              self.edges,self.flux,self.total])
        wp.launch(_gather,self.h.shape,inputs=[self.h,self.params,self.flux,self.links,self.rim,self.escaped])

    def relax(self, heights, gravity, slopes, lips, angular, passes):
        if heights.shape!=self.h.shape or gravity.shape!=(self.worlds,3) or passes<0:
            raise ValueError('Invalid transport batch')
        normal = np.maximum(2.,-gravity[:,2])
        params = np.empty((self.worlds,6))
        params[:,:2] = gravity[:,:2]/normal[:,None]
        params[:,2] = .5/normal
        params[:,3] = DX*np.asarray(slopes)
        params[:,4] = FLOOR
        params[:,5] = lips
        with wp.ScopedDevice(self.device):
            self.h.assign(np.ascontiguousarray(heights,dtype=np.float64))
            self.params.assign(params)
            if angular is None:
                self.angular.zero_()
            else:
                self.angular.assign(np.ascontiguousarray(angular,dtype=np.float64))
            self.escaped.zero_()
            self.total.zero_()
            if self.graph is not None:
                for _ in range(passes//4):
                    wp.capture_launch(self.graph)
                passes %= 4
            for _ in range(passes):
                self._pass()
            heights[:] = self.h.numpy()
            return self.escaped.numpy().copy(),self.total.numpy().sum(1)

    def compress(self, bed, stress):
        inputs = np.concatenate((bed.initial-FLOOR,bed.depth,stress,bed.indentation,[bed.batch.hardness]))
        with wp.ScopedDevice(self.device):
            self.h.assign(bed.h[None])
            self.inputs.assign(inputs[None])
            wp.launch(_compress,self.depth.shape,inputs=[self.h,self.inputs,self.cells,self.count,self.depth])
            return self.depth.numpy()[0].copy()


_thread = local()


def workspace():
    from coforobo.physics import device_name
    if not hasattr(_thread,'get'):
        _thread.get = lru_cache(maxsize=2)(Transport)
    return _thread.get(device_name())
