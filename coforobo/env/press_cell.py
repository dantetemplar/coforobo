"""Experimental 18 g basket and density-dependent bed. Dimensions in SI, forces in N."""


from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self

import mujoco as mj
import numpy as np

from coforobo.env.bed import FLOOR, POINTS, ZONE, Bed
from coforobo.env.cell import Cell, Domain
from coforobo.env.granules import Granules
from coforobo.env.powder import Batch
from coforobo.scene.tools import portafilter as pf
from coforobo.types import ContactPair, JsonObject

VERSION = 'palm-press-2'
FIRST = 'palm-press-1'
LIP = -.0015  # outside height 24.5 mm, screen bottom -26 mm
R = .0295  # assumed 0.5 mm sheet on a 60 mm body; NOT measured manufacturer bore
AREA = np.pi*R**2
DOSE = .018
CENTRE = -.021
PATCH_AREA = np.bincount(ZONE)*AREA/len(POINTS)


class ZoneBed(Bed):
    lip = LIP

    def __init__(self, batch: Batch, *, dose: float = DOSE, bulk: float | None = None) -> None:
        super().__init__(batch)
        self.bulk = (284.+(batch.loose-.013425)*16000) if bulk is None else bulk
        if not (230 <= self.bulk <= 400 and .010 <= dose <= .024):
            raise ValueError('Unsupported powder')
        self.dose_kg = dose
        self.capacity = dose/self.bulk*len(self.h)/AREA
        self.mass = np.zeros(7)
        self.strain = np.zeros(7)
        self.indentation = np.full(7, np.inf)

    def install(self, spec: mj.MjSpec) -> None:
        # The largest sphere sizes are used for static BVH construction only.
        for i in range(7):
            patch = spec.geom(f'bed_{i}')
            patch.pos[2] = CENTRE
            patch.size[0] = .040
            patch.solref[:] = [.007, 1.]
            patch.solimp[:] = [.78, .93, .0008, .5, 2.]
        spec.geom('grounds').size[0] = .0266

    def update_heights(self) -> None:
        self.initial = np.full(7, FLOOR)
        np.maximum.at(self.initial, ZONE, self.h+FLOOR)
        self.mass = np.bincount(ZONE, self.h)*self.bulk*AREA/len(self.h)

    def surface(self) -> np.ndarray:
        return FLOOR+self.h*(1.-self.strain[ZONE])

    def apply(self, model: mj.MjModel, fill: float) -> None:
        first = model.geom('bed_0').id
        sl = slice(first, first+7)
        radius = self.initial-self.depth-CENTRE
        if radius.max() > .040:
            raise ValueError('Pressure nodes outside compiled envelope')
        model.geom_contype[sl] = np.where(radius > 0., 4, 0)
        model.geom_size[sl, 0] = np.maximum(.00001, radius)
        model.geom('grounds').rgba[3] = 0.  # SurfaceView draws the actual grid
        model.geom('run_lamp').rgba[:3] = [1., .73, .04] if 0 < fill < 1 else [.08, .10, .09]

    @property
    def density(self) -> np.ndarray:
        return self.bulk/(1.-self.strain)

    def resistance(self) -> float:
        # Assumed pressure-vs-relative-density law, not a measured roast calibration.
        # Positive yield threshold and exponential strain hardening. No target height.
        return self.batch.hardness*(900.+1300.*np.expm1(5.*(self.density/self.bulk-1.)))

    def advance(self, forces: np.ndarray) -> np.ndarray:
        if forces.max() <= 0:
            return self.depth
        if self.fill < 1 or float(np.min(self.mass)) <= 0:
            raise ValueError('Insufficient deposition')
        self.bound = True
        stress = forces/PATCH_AREA
        # Plastic flow cannot run ahead of elastic contact and open a gap in one solver step.
        plastic = .001*np.maximum(stress-self.resistance(), 0.)/6500.
        self.strain += np.minimum(plastic, .35*self.indentation/(self.initial-FLOOR))
        if not np.isfinite(self.strain).all() or float(np.max(self.strain)) >= .65:
            raise ValueError('Material model exceeded compression range')
        self.depth = (self.initial-FLOOR)*self.strain
        return self.depth


class Grounds(ZoneBed):
    """812 yielding columns, seven normal-force nodes; only touched columns can settle."""

    def __init__(self, batch: Batch, *, dose: float = DOSE, bulk: float | None = None,
                 hybrid: bool = True, avalanche: bool = True) -> None:
        super().__init__(batch, dose=dose, bulk=bulk)
        if hybrid:
            self.grains = Granules(R, dose/self.bulk, avalanche=avalanche)

    def surface(self) -> np.ndarray:
        ceiling = (self.initial-FLOOR-self.depth)[ZONE]
        return FLOOR+np.minimum(self.h, ceiling) if self.bound else FLOOR+self.h

    @property
    def density(self) -> np.ndarray:
        height = self.surface()-FLOOR
        ratio = np.divide(self.h, height, out=np.ones_like(height), where=height > 0)
        return self.bulk*ratio

    def advance(self, forces: np.ndarray) -> np.ndarray:
        if forces.max() <= 0:
            return self.depth
        if self.fill < 1 or float(np.min(self.mass)) <= 0:
            raise ValueError('Insufficient deposition')
        self.bound = True
        stress = forces/PATCH_AREA
        if self.engine == 'mjlab':
            from coforobo.env.warp_material import workspace
            self.depth = workspace().compress(self,stress)
        else:
            height = self.surface()-FLOOR
            ratio = np.divide(self.h, height, out=np.ones_like(height), where=height > 0)
            cell_stress = self.batch.hardness*(900.+1300.*np.expm1(5.*(ratio-1.)))
            resisting = np.bincount(ZONE, cell_stress*(ratio > 1.))/np.bincount(ZONE)
            plastic = .001*np.maximum(stress-resisting, 0.)/6500.
            self.depth = self.depth+np.minimum(plastic*(self.initial-FLOOR), .35*self.indentation)
        if not np.isfinite(self.depth).all() or np.any(self.depth >= .65*(self.initial-FLOOR)):
            raise ValueError('Material model exceeded compression range')
        return self.depth


@dataclass(frozen=True)
class Station(Domain):
    coffee: str = 'hybrid-2'

    @classmethod
    def from_record(cls, domain: JsonObject) -> Self:
        # Unmarked episodes predate free flight. Do not silently reinterpret
        # old demonstrations or audits using different payloads and contacts.
        version = domain.get('coffee', 'columns')
        if version not in ('columns', 'hybrid-1', 'hybrid-2'):
            raise ValueError('Unknown coffee model')
        return replace(super().from_record(domain), coffee=version)

    def material(self) -> Grounds:
        return Grounds(self.batch, hybrid=self.coffee != 'columns', avalanche=self.coffee == 'hybrid-2')

    def configure(self, spec: mj.MjSpec) -> None:
        super().configure(spec)
        # Firmer 4 mm tamping mat: the generic 20 ms solver setting allowed
        # over 1 mm of sink and loaded the side wall rather than the bottom.
        spec.geom('mat').priority = 1
        spec.geom('mat').solref[:] = [.0095, 1.]
        # The single palm hull bridges a ~0.9 mm recess at the point of load.
        import trimesh
        from coforobo_h2 import resources as h2_resources

        from coforobo.scene.tool_geometry import bands, contact_options
        palm = spec.body('right_hand_mount')
        shell, = [g for g in palm.geoms if g.contype]
        mesh_palm = trimesh.load_mesh(h2_resources.G1_HAND_ASSETS/'right_hand_palm_link.STL')
        for k, vertices in enumerate(bands(mesh_palm, [1., 0., 0.], [43, 49, 52, 54, 57, 60, 64, 69])):
            name = f'palm_band_{k}'
            spec.add_mesh(name=name, uservert=vertices.ravel().tolist())
            palm.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name, pos=shell.pos.copy(),
                          density=0., rgba=[0., 0., 0., 0.], group=3, **contact_options(shell))
        shell.contype = shell.conaffinity = 0
        # Keep the physical bottom, heel, handle and fork datum. Shorten the actual
        # filter and retaining collar, including the metal attachment to the handle.
        def mesh(name: str, part: trimesh.Trimesh) -> None:
            m = spec.mesh('pf_'+name)
            m.uservert = (part.vertices*.001).ravel()
            m.userface = part.faces.ravel()

        mesh('basket_wall', pf.ring(pf.BASKET_WALL))
        holder = pf.parts()['holder'].copy()
        holder.vertices[:, 2] = -21+(holder.vertices[:, 2]+18)*17.6/28
        mesh('holder', holder)
        neck = pf.parts()['stem'].copy()
        neck.vertices[:, 2] -= 12.*np.clip((72-neck.vertices @ pf.ALONG)/39, 0., 1.)
        mesh('stem', neck)
        for g in spec.body('basket').geoms:
            if not g.name and g.type == mj.mjtGeom.mjGEOM_BOX:
                g.pos[2], g.size[2] = -.0078, .00157
        for i in range(24):
            a = i*np.pi/12
            for name, inner, outer, low, high in [('rim' if not i else f'rim_{i}', R, .035, -.021, LIP),
                    (f'flange_{i}', .035, .039, -.0065, -.0035),
                    (f'wall_{i}', .028, .030, -.025, -.021)]:
                g = spec.geom(name)
                radius = (outer+inner)/2
                g.pos[:] = [radius*np.cos(a), radius*np.sin(a), (low+high)/2]
                g.size[:] = [(outer-inner)/2, radius*.132, (high-low)/2]

    def build(self, *, material: Bed | None = None, fixed: bool = False) -> tuple[mj.MjModel, Bed]:
        return super().build(material=self.material() if material is None else material, fixed=fixed)


class PressCell(Cell):
    """Allow real wood contact with the right palm and proximal pads; no metal shortcuts."""
    def __init__(self, domain: Station, model: mj.MjModel, bed: Bed, initial: np.ndarray) -> None:
        super().__init__(domain, model, bed, initial)
        self.palm_id = model.body('right_hand_mount').id
        self.right.update({model.body(f'right_hand_{name}_0_link').id: k
                           for k, name in enumerate(('thumb', 'middle', 'index'))})
        self.parked = 0
        self.free_left = False

    def lost_grasp(self, grip: bool | np.ndarray, on_mat: bool, height: float) -> bool:
        if self.free_left:
            return not on_mat or abs(height) > .003
        return super().lost_grasp(grip, on_mat, height)

    def contacts(self, phase: str) -> ContactPair:
        self.palm_n = 0.
        answer = super().contacts(phase)
        t = self.trace
        landed = self.returned and t['base_n'][-1] > .5 and t['heel_n'][-1] > .1
        self.parked = self.parked+1 if landed else 0
        self.free_left |= self.parked >= 150
        t['palm_n'].append(self.palm_n)
        # Resultant forces ON the tamper, not sums of normal magnitudes.
        loads = np.zeros((3, 3))
        self.powder.indentation.fill(0.)
        if self.palm_n or t['right_n'][-1].any() or t['tamp_n'][-1]:
            f = np.empty(6)
            tool = self.model.body('tamper').id
            for j in range(self.data.ncon):
                contact = self.data.contact[j]
                a, b = self.model.geom_bodyid[contact.geom]
                if tool not in (a, b):
                    continue
                other, sign = (a, 1) if b == tool else (b, -1)
                channel = 0 if other == self.palm_id else 1 if other in self.right else 2
                if channel == 2 and other == self.model.body('basket').id:
                    node = self.patches[self.names[contact.geom[0 if a == other else 1]]]
                    self.powder.indentation[node] = max(self.powder.indentation[node], -contact.dist)
                if other == self.model.body('basket').id or channel < 2:
                    mj.mj_contactForce(self.model, self.data, j, f)
                    loads[channel] += sign*contact.frame.reshape(3, 3).T @ f[:3]
        t['tool_forces'].append(loads)
        return answer
