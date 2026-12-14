"""Full H2 cycle starting with a free portafilter resting on the mat."""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from coforobo.world.grind import Cycle, CycleError
from coforobo.world.h2_servo import Servo
from coforobo.world.pickup_motion import HANDLE_HEIGHT, pickup_plan
from coforobo.world.robot import OUT, ROBOT, vector

SCENE = OUT / "pickup.xml"
ROLLOUT = OUT / "pickup/pickup.npz"


def build():
    if ROBOT != "h2":
        raise ValueError("The pickup controller requires H2")
    tree = ET.parse(OUT / "wbc/wbc_replay.xml")
    root = tree.getroot()
    hand = root.find(".//body[@name='left_hand_mount']")
    tool = hand.find("body[@name='basket']")
    hand.remove(tool)
    root.findall("worldbody")[-1].append(tool)
    # The 26 mm deep basket and heel both rest on the top surface of the mat.
    mat = root.find(".//geom[@name='mat']")
    top = float(mat.get("pos").split()[2]) + float(mat.get("size").split()[2])
    tool.attrib.update(pos=vector([.37, .05, top + .026]), quat="1 0 0 0")
    ET.SubElement(tool, "freejoint", name="portafilter")

    def shaft(r, z):
        return [-r / np.sqrt(2), -r / np.sqrt(2), z]

    # Raised rubber sleeve and a small rest at its end. No weld, spring or
    # other connection between the holder and H2, including after closure.
    handle = tool.find("geom[@name='handle']")
    handle.attrib.update(fromto=vector(shaft(.07, HANDLE_HEIGHT) + shaft(.18, HANDLE_HEIGHT)),
                         size=".015", priority="2", friction="1.8 .008 .004", condim="6",
                         solref=".004 1", solimp=".95 .99 .0002")
    ET.SubElement(tool, "geom", name="heel", type="cylinder", pos=vector(shaft(.175, -.014)),
                  size=".012 .012", material="rubber", contype="2", density="0")
    for geom in tool.findall("geom"):
        if geom.get("contype") == "2":
            geom.set("conaffinity", "1")  # collide with the hand as well as the station
    root.find("option").attrib.update(cone="elliptic", impratio="100", iterations="60")
    # Compliant left fingers, retaining the original effort and joint limits.
    for joint in hand.iter("joint"):
        joint.set("frictionloss", ".025")
        root.find(f"actuator/position[@joint='{joint.get('name')}']").set("kp", "35")
    tree.find("compiler").set("meshdir", "../data")
    ET.indent(tree)
    tree.write(SCENE)
    return mj.MjModel.from_xml_path(str(SCENE))


class PickupCycle(Cycle):
    def __init__(self, model, paths, initial_path="approach"):
        super().__init__(model, paths, initial_path=initial_path)
        self.servo = Servo(model)
        self.digits = {model.body(f"left_hand_{finger}_link").id: k
                       for k, finger in enumerate(("thumb_2", "middle_1", "index_1"))}
        self.contacts_by_id = {model.geom(n).id: n for n in (
            "basket_base", "heel", "handle", "fork", "mat", "cap", "finger_pad")}
        self.ground = set(np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_PLANE))
        self.feet = {model.body(f"{side}_ankle_pitch_link").id for side in ("left", "right")}
        self.floor_z = model.body("basket").pos[2]
        self.lost = 0.

    def command(self, desired, speed):
        data = self.data
        return self.servo.command(desired, speed, data.qpos[:52], data.qvel[:51], data.qfrc_bias[:51])

    def contacts(self, phase):
        m, d = self.model, self.data
        grip = np.zeros(3)
        mat = support = press = 0.
        wrench = np.empty(6)
        for i, contact in enumerate(d.contact):
            a, b = contact.geom
            names = {self.contacts_by_id.get(a), self.contacts_by_id.get(b)}
            bodies = {m.geom_bodyid[a], m.geom_bodyid[b]}
            if (a in self.ground or b in self.ground) and self.feet.intersection(bodies):
                continue
            mj.mj_contactForce(m, d, i, wrench)
            force = wrench[0]
            if names == {"basket_base", "fork"}:
                support += force
            elif names == {"cap", "finger_pad"}:
                press += force
            elif names == {"mat", "tamper_base"}:
                continue  # Independent load: never count it as support for the portafilter.
            elif "mat" in names and ("basket_base" in names or "heel" in names):
                mat += force
            elif "handle" in names and self.digits.keys() & bodies:
                digit, = self.digits.keys() & bodies
                grip[self.digits[digit]] += force
            else:
                parts = [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in (a, b)]
                raise CycleError(f"Unexpected contact in {phase} at {d.time:.3f}: {parts}")
        self.trace["grip_n"].append(grip)
        self.trace["mat_n"].append(mat)
        return support, press

    def step(self, phase, target):
        done = super().step(phase, target)
        grip = self.trace["grip_n"][-1]
        mat = self.trace["mat_n"][-1]
        height = self.trace["basket_xyz"][-1][2] - self.floor_z
        grasped = grip.min() > .5
        if phase == "approach":
            return mat > 1 and grip.max() < .05
        if phase == "grasp":
            return grasped and mat > 1
        if phase not in ("look", "align", "close", "retry_open", "retry_clear", "retry_park"):
            self.lost = 0. if grasped else self.lost + self.dt
            if self.lost > .02:
                raise CycleError(f"Lost grasp during {phase} at {self.data.time:.3f}s")
            if phase == "pickup":
                return grasped and height > .110 and mat == 0
            if mat > .1 or height < .095:
                raise CycleError(f"Holder dropped during {phase}")
        return done

    def grasp(self):
        self.move("approach", 1.45)
        self.move("close", .55)
        self.move("grasp", .40, dwell=.08)

    def raise_holder(self):
        self.move("pickup", 1.45, dwell=.10)

    def transport(self):
        self.move("insert", 5.)
        self.move("seat", .50, dwell=.15)
        self.move("reach", 2.6)
        self.move("push", .7, dwell=.12)
        self.move("release", .6, path="push", reverse=True)
        self.move("retract", 2.6, path="reach", reverse=True)
        self.move("grind", 1., path="seat", hold=True)
        self.move("lift", .50, path="seat", reverse=True)
        self.move("withdraw", 5., path="insert", reverse=True)
        self.move("hold", 1.5, path="pickup", hold=True, dwell=1.5)

    def run(self):
        self.grasp()
        self.raise_holder()
        self.transport()
        return {key: np.asarray(values) for key, values in self.trace.items()}


def main():
    model = build()
    cycle = PickupCycle(model, pickup_plan(model))
    log = cycle.run()
    np.savez_compressed(ROLLOUT, dt=cycle.dt, **log)
    print(f"{cycle.data.time:.2f} s | lift {(log['basket_xyz'][-1, 2] - cycle.floor_z)*1000:.1f} mm | "
          f"travel {log['travel'].max()*1000:.2f} mm | fork {log['fork_n'].max():.2f} N | "
          f"dose {log['dose'][-1]:.0%}")
    print(ROLLOUT)


if __name__ == "__main__":
    main()
