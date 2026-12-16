"""Heel-free 58 mm portafilter. Native H2, separate from frozen Held Press 1.

A free tool rests on the basket edge and the handle itself. No foot geom,
constraint, stabilizer or target pose is added to the tool. Reset orientation
comes from the two lowest surfaces, not from the controller.
"""


from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.control.controller import Controller
from coforobo.control.dex3 import Dex3Skin
from coforobo.control.proprio import SensorBus
from coforobo.env.bed import Bed
from coforobo.env.cell import Cell
from coforobo.env.cell_env import Environment
from coforobo.env.press_cell import Station
from coforobo.env.tamp_scene import PATCHES, TampFusion
from coforobo.scene.grind import Cycle, CycleError
from coforobo.scene.tool_geometry import group
from coforobo.scene.tools import portafilter as pf
from coforobo.types import ContactPair, JsonObject

VERSION = 'bottomless-58-no-heel-1'


def rest_pose(model: mj.MjModel) -> np.ndarray:
    """Tangent of the visible wood and bottom circle, retaining drawn XY/yaw."""
    mat = model.geom('mat')
    base = model.geom('basket_base')
    depth = base.size[1]-base.pos[2]
    radius = base.size[0]
    wood = pf.parts()['handle'].vertices*.001
    reach = wood @ pf.ALONG-radius
    if np.any(reach<=0.) or np.any(wood[:,2]<=-depth):
        raise ValueError('Different handle profile')
    tilt = np.arctan2(wood[:,2]+depth,reach).min()
    z = mat.pos[2]+mat.size[2]+depth*np.cos(tilt)+radius*np.sin(tilt)
    start = model.joint('portafilter').qposadr.item()
    pose = model.qpos0[start:start+7].copy()
    yaw = Rotation.from_quat(pose[[4,5,6,3]])
    pose[2] = z
    rotation = yaw*Rotation.from_rotvec(tilt*pf.ACROSS)
    if not isinstance(rotation, Rotation):
        raise TypeError('Invalid tool rotation')
    pose[3:] = rotation.as_quat()[[3,0,1,2]]
    return pose


@dataclass(frozen=True)
class BareStation(Station):
    tool: str = VERSION

    def configure(self,spec: mj.MjSpec) -> None:
        if self.tool!=VERSION:
            raise ValueError('Unexpected tool version')
        super().configure(spec)
        # The old mesh served *both* rendering and collision. Remove it before
        # compilation. Its density was zero; the explicit 380 g inertia stays.
        spec.delete(spec.geom('heel'))
        spec.delete(spec.mesh('pf_heel'))

    @classmethod
    def from_record(cls, domain: JsonObject) -> Self:
        if domain.get('tool')!=VERSION:
            raise ValueError('Not a heel-free recording')
        return super().from_record(domain)

    def build(self, *, material: Bed | None = None, fixed: bool = False) -> tuple[mj.MjModel, Bed]:
        model,bed = super().build(material=material, fixed=fixed)
        start = model.joint('portafilter').qposadr.item()
        model.qpos0[start:start+7] = rest_pose(model)
        return model,bed


def check_model(m: mj.MjModel) -> None:
    if (mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'heel')!=-1 or
            mj.mj_name2id(m,mj.mjtObj.mjOBJ_MESH,'pf_heel')!=-1 or m.neq or
            m.joint('portafilter').type.item()!=mj.mjtJoint.mjJNT_FREE or
            not np.isclose(m.body('basket').mass.item(),.380)):
        raise ValueError('Expected free heel-free 380 g portafilter')


class BareCell(Cell):
    """Same grinding, material transport and sensor bus, no heel servo.

    The historical PickupCycle initializer requires a geom called heel and
    PressCell offers a release exemption. Neither applies to this cell.
    """
    def __init__(self, domain: BareStation, model: mj.MjModel, bed: Bed, initial: np.ndarray) -> None:
        check_model(model)
        if not isinstance(domain,BareStation):
            raise ValueError('Wrong station type')
        Cycle.__init__(self,model,{'init':lambda _:initial},initial_path='init')
        self.domain,self.powder = domain,bed
        self._init_feedback(model)
        self.compression = bed.depth
        self.names = [group(model.geom(i).name) for i in range(model.ngeom)]
        self.rails = {model.geom(k).id for k in ('fork','fork_b')}
        self.base_id = model.geom('basket_base').id
        self.ground = set(np.flatnonzero(model.geom_type==mj.mjtGeom.mjGEOM_PLANE))
        self.feet = {model.body(s+'_ankle_pitch_link').id for s in ('left','right')}
        self.digits = {model.body('left_hand_'+f+'_link').id:i
                       for i,f in enumerate(('thumb_2','middle_1','index_1'))}
        self.right = {model.body(f'right_hand_{name}_{j}_link').id:i
                      for i,name in enumerate(('thumb','middle','index')) for j in range(3 if i==0 else 2)}
        self.palm_id = model.body('right_hand_mount').id
        self.patches = {f'bed_{i}':i for i in range(PATCHES)}
        self.return_tick = None
        self.fields = []
        self.wrench = np.zeros(3)
        basket = model.body('basket')
        self.mass0,self.ipos0,self.inertia0 = basket.mass.item(),basket.ipos.copy(),basket.inertia.copy()
        self.floor_z = model.qpos0[model.joint('portafilter').qposadr.item()+2]
        mat = model.geom('mat')
        self.level_z = mat.pos[2]+mat.size[2]+model.geom('basket_base').size[1]-model.geom('basket_base').pos[2]

    def _init_feedback(self, model: mj.MjModel) -> None:
        self.controller = Controller()
        self.controller.servo.observer = self.controller.fusion = TampFusion()
        self.bus,self.skin = SensorBus(model),Dex3Skin(model)

    def lost_grasp(self,grip: bool | np.ndarray,on_mat: bool,height: float) -> bool:
        if self.returned:
            # A level basket sits lower than at the inclined reset. Neither a
            # landing nor a successful press ever permits releasing the grip.
            return not grip or height+self.floor_z < self.level_z-.003
        return super().lost_grasp(grip,on_mat,height)

    def step(self, phase: str | np.ndarray, target: np.ndarray | None = None) -> str | bool | None:
        goal_target = phase if target is None else target
        if not isinstance(goal_target, np.ndarray):
            raise TypeError('Missing target')
        if abs(goal_target[self.pos]-self.prev).max()>.004:
            raise ValueError('Discontinuous corrected command')
        failure = super().step(goal_target)
        if isinstance(failure, bool):
            failure = None if not failure else 'Step failed'
        if not failure and self.picked and self.trace['handle_mat_n'][-1]>0.:
            return 'Handle supported by mat after pickup'
        return failure

    def contacts(self, phase: str) -> ContactPair:
        # Classify by actual geom pairs, never by task stage. In particular
        # wood/mat is not a finger grasp and does not count as bottom support.
        m,d = self.model,self.data
        grip,right,patches = np.zeros(3),np.zeros(3),np.zeros(PATCHES)
        base = handle = park = button = fork = tamp = shear = palm = 0.
        pads = np.zeros(2)
        self.wrench.fill(0.)
        self.powder.indentation.fill(0.)
        loads = np.zeros((3,3))
        tool = m.body('tamper').id
        force = np.empty(6)
        for i in range(d.ncon):
            c = d.contact[i]
            a,b = c.geom
            bodies = set(m.geom_bodyid[c.geom])
            if (a in self.ground or b in self.ground) and self.feet & bodies:
                continue
            names = {self.names[a],self.names[b]}
            mj.mj_contactForce(m,d,i,force)
            n = force[0]
            if self.base_id in c.geom and (a in self.rails or b in self.rails):
                fork += n
                pad = a if a in self.rails else b
                pads[int(pad==m.geom('fork_b').id)] += n
                self.wrench += (1 if b==self.base_id else -1)*c.frame.reshape(3,3).T @ force[:3]
            elif names=={'cap','finger_pad'}:
                button += n
            elif names=={'mat','basket_base'}:
                base += n
            elif names=={'mat','handle'}:
                handle += n
            elif names=={'mat','tamper_base'}:
                park += n
            elif 'handle' in names and self.digits.keys() & bodies:
                digit, = self.digits.keys() & bodies
                grip[self.digits[digit]] += n
            elif 'tamper_knob' in names and self.palm_id in bodies:
                palm += n
            elif 'tamper_knob' in names and self.right.keys() & bodies:
                digit, = self.right.keys() & bodies
                right[self.right[digit]] += n
            elif 'tamper_base' in names and self.patches.keys() & names:
                patch, = self.patches.keys() & names
                j = self.patches[patch]
                patches[j] += n
                self.powder.indentation[j] = max(self.powder.indentation[j],-c.dist)
                tamp += n
                shear += np.linalg.norm(force[1:3])
            else:
                parts = [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in c.geom]
                raise CycleError(f'Unexpected contact at {d.time:.3f}: {parts}')
            if tool in bodies and 'mat' not in names:
                other, = bodies-{tool}
                channel = 0 if other==self.palm_id else 1 if other in self.right else 2
                sign = 1 if m.geom_bodyid[b]==tool else -1
                loads[channel] += sign*c.frame.reshape(3,3).T @ force[:3]
        for key,value in dict(grip_n=grip,mat_n=base+handle,base_n=base,handle_mat_n=handle,park_n=park,
                              right_n=right,palm_n=palm,tamp_n=tamp,patch_n=patches,shear_n=shear,
                              depth=self.compression,fork_pads_n=pads,tool_forces=loads).items():
            self.trace[key].append(value)
        return fork,button


class BareEnv(Environment):
    domain_type = BareStation
    plant = BareCell
    horizon = 70000

    def evaluate(self) -> JsonObject:
        # The old Cell evaluator requires a heel and a fixed compression stroke.
        from coforobo.audit.bare_score import evaluate
        assert isinstance(self._cell, BareCell)
        result = evaluate(self._cell, str(self.failure) if self.failure else None)
        return dict(result, task_success=result['physical'], spill_fraction=self._cell.powder.lost)
