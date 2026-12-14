"""Physical evaluation of the experimental palm press. No old percentage-of-stroke score."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.common.barista import assess as score_grind
from experiments.common.bed import FLOOR, ZONE
from experiments.common.cell_teacher import save
from experiments.common.press_cell import DOSE, LIP, R, PressCell, Station, VERSION, FIRST, ZoneBed


def assess(w, info):
    n = len(w['ctrl'])
    if info.get('failure') or not n:
        return dict(samples=n, success=False, failure=info.get('failure') or 'Incomplete')
    anchor = info['return_tick']
    prefix = {k: w[k][:anchor] for k in ('grip_n', 'mat_n', 'fork_n', 'pad_n', 'basket_xyz', 'travel', 'dose',
                                        'ctrl', 'steady')}
    q = w['qpos']
    prefix.update(qpos=q[:anchor, :60], dt=.001)
    grind = score_grind(prefix, info['domain']['pose'], None, vectors=w['force_vectors'][:anchor], variable_native=True)
    errors = []

    def require(ok, reason):
        if not ok:
            errors.append(reason)

    require(grind['task_success'], 'Incomplete grinding')
    require(w['dose'][-1] == 1 and w['spill'] <= .02, 'Incomplete or spilled dose')
    basket = Rotation.from_quat(q[:, [57, 58, 59, 56]])
    tool = Rotation.from_quat(q[:, [64, 65, 66, 63]])
    rel = basket.inv().apply(q[:, 60:63]-q[:, 53:56])
    tilt = np.degrees(np.arccos((basket.inv()*tool).as_matrix()[:, 2, 2].clip(-1, 1)))
    offset = np.linalg.norm(rel[:, :2], axis=1)
    palm, fingers, reaction = w['tool_forces'].transpose(1, 0, 2)
    vertical = reaction[:, 2]
    lateral = np.linalg.norm(reaction[:, :2], axis=1)
    active = np.flatnonzero(vertical > .5)
    if not len(active):
        return dict(samples=n, success=False, failure='No pressure')
    start, end, peak = int(active[0]), int(active[-1]), int(vertical.argmax())
    strong = vertical > vertical.max()*.85
    palm_share = -palm[strong, 2].sum()/vertical[strong].sum()
    require(peak > anchor and start < peak < end and len(active) > 250, 'Missing continuous stroke')
    require(np.max(np.diff(active), initial=0) <= 20, 'Repeated contact')
    require(np.all(w['patch_n'][strong].sum(0) > 0), 'Incomplete pressure coverage')
    require((w['base_n'][active] > .5).all() and (w['heel_n'][active] > .1).all(), 'Lost support')
    require((w['park_n'][active] < .1).all(), 'Tamper supported elsewhere')
    require(tilt[active].max() < 2 and offset[active].max() < R-.029, 'Off-centre press')
    require(palm_share > .5, 'Not supported by palm')
    require(50 < vertical.max() < 115 and lateral[strong].max() < .25*vertical.max(), 'Load outside experimental range')
    require(np.ptp(rel[peak-119:peak+1, 2]) < .00025, 'No settlement plateau')
    z = q[:, 62]-q[0, 62]
    air = (z > .003) & (vertical < .1) & (w['park_n'] < .1)
    missed = int((w['right_n'][air].sum(1)+w['palm_n'][air] < .5).sum())
    require(z[:start].max() > .06 and z[end:].max() > .06 and not missed, 'Airborne loss or missing lift')
    require((w['park_n'][-500:] > .5).all() and (w['right_n'][-500:].sum(1)+w['palm_n'][-500:] < .1).all()
            and np.linalg.norm(q[-1, 60:62]-q[0, 60:62]) < .010 and tool.as_matrix()[-1, 2, 2] > .999,
            'Not parked and released')
    require((w['base_n'][-500:] > .5).all() and (w['heel_n'][-500:] > .1).all(), 'Unstable finish')
    height = w['final_surface']
    density = w['density']
    require(height.max() < LIP and height.min() > FLOOR and np.ptp(height) < .001, 'Uneven or uncompressed')
    local = density[ZONE] if density.size == 7 else density
    mass = (height-FLOOR)*local*np.pi*R**2/len(height)
    require(abs(mass.sum()-DOSE*(1-w['spill'])) < 1e-10, 'Lost material balance')
    extra = {}
    if 'holder_mode' in info:
        from experiments.common.held_press import VERSION as HELD
        if info['holder_mode'] != HELD:
            raise ValueError('Unknown holder mode')
        first = int(np.flatnonzero(q[:, 55] > q[0, 55]+.003)[0])
        contact = np.asarray(w['grip_n'])[first:]
        gaps = int((contact.min(1) <= .5).sum())
        require(gaps == 0, 'Left grip interrupted')
        yaw = 45.+basket.as_euler('ZYX', degrees=True)[:, 0]
        heel = q[:, 53:56]+basket.apply([-.175/np.sqrt(2), -.175/np.sqrt(2), -.026])
        margin = np.array([.17, .127])-.012-np.abs(heel[active, :2]-[.39, 0.])
        require(margin.min() > 0., 'Heel outside mat')
        extra['hold'] = dict(from_ms=first, samples=len(contact), gaps_ms=gaps,
             digit_min_N=contact.min(0).tolist(), press_digit_min_N=w['grip_n'][active].min(0).tolist(),
             actual_yaw_deg=float(yaw[peak]), heel_margin_mm=float(margin.min()*1000),
             rotation_during_press_deg=float(np.ptp(yaw[active])),
             motion_during_press_mm=float(1000*np.linalg.norm(q[active, 53:55]-q[start, 53:55], axis=1).max()))
    return dict(**extra, samples=n, success=not errors, failure='; '.join(errors) or None, grinding=grind,
                first_ms=start, peak_ms=peak, last_ms=end, peak_N=float(vertical.max()),
                palm_down_at_peak_N=float(-palm[peak, 2]), fingers_down_at_peak_N=float(-fingers[peak, 2]),
                palm_share=float(palm_share), peak_lateral_N=float(lateral[active].max()),
                heel_min_N=float(w['heel_n'][active].min()), base_min_N=float(w['base_n'][active].min()),
                max_tilt_deg=float(tilt[active].max()), max_offset_mm=float(offset[active].max()*1000),
                missing_contact_ms=missed, height_mm=float((height.mean()-FLOOR)*1000),
                free_to_lip_mm=float((LIP-height.mean())*1000), relief_mm=float(np.ptp(height)*1000),
                compression_mm=float(1000*(w['loose'].mean()+FLOOR-height.mean())),
                inserted_mm=float((LIP-rel[active, 2].min())*1000), spill=float(w['spill']),
                initial_density_kg_m3=info['bulk'],
                final_density_kg_m3=[float(density.min()), float(density.mean()), float(density.max())])


def replay(folder, *, verify_packets=False):
    info = json.loads((folder/'initial.json').read_text())
    if info['environment'] not in (FIRST, VERSION) or info['mujoco'] != mj.__version__ or info['failure']:
        raise ValueError('Different or interrupted episode')
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    cfg = Station.from_record(info['domain'])
    m, bed = cfg.build(material=ZoneBed(cfg.batch) if info['environment'] == FIRST else None)
    initial = m.qpos0.copy()
    initial[7:52] = w['qpos'][0, 7:52]
    from experiments.common.held_press import HeldCell
    c = (HeldCell if 'holder_mode' in info else PressCell)(cfg, m, bed, initial)
    sensor_errors = {}
    if verify_packets:
        from experiments.common.proprio import Packet
        with np.load(folder/'telemetry.npz') as src:
            packets = {k: src[k] for k in Packet.__annotations__}
            goals = src['desired']
            np.testing.assert_array_equal(np.clip(src['command'], *m.actuator_ctrlrange.T), w['ctrl'])
        if (goals.shape != (len(w['ctrl']), 45) or not np.isfinite(goals).all() or
                abs(np.diff(goals, axis=0)).max() > .004 or any(len(p) != len(goals) or not np.isfinite(p).all()
                                                                for p in packets.values())):
            raise ValueError('Bad held-press telemetry')
        # Reconstruct the controller as well as the plant. No teacher logic.
        original = c.command

        def command(desired, speed):
            u = original(desired, speed)
            i = len(c.trace['ctrl'])
            packet = c.controller.history[-1][0]
            for k, values in packets.items():
                sensor_errors[k] = max(sensor_errors.get(k, 0.), float(np.max(np.abs(values[i]-getattr(packet, k)))))
            return u
        c.command = command
    else:
        c.command = lambda desired, speed: w['ctrl'][len(c.trace['ctrl'])]
    for i in range(len(w['ctrl'])):
        if verify_packets:
            initial[c.pos] = goals[i]
        error = c.step(initial)
        if error:
            raise ValueError(error)
    errors = sensor_errors
    for k, v in {**c.trace, 'fields': c.fields, 'end_qpos': c.data.qpos, 'end_qvel': c.data.qvel,
                 'final_surface': bed.surface(), 'density': bed.density, 'spill': bed.lost, 'loose': bed.h}.items():
        errors[k] = float(np.max(np.abs(w[k].astype(float)-np.asarray(v, float))))
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1e-8:
        raise ValueError(errors)
    result = assess(w, info)
    if info['environment'] == FIRST:
        result['final_density_kg_m3'] = bed.density.tolist()
    if result != json.loads((folder/'result.json').read_text()):
        raise ValueError('Different result')
    return dict(steps=len(w['ctrl']), success=result['success'], max_errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    output = replay(args.folder)
    save(args.folder/'replay.json', output)
    print(output)
