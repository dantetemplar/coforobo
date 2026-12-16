"""Independent physical replay of the actual actuator controls, not of a planned trajectory."""


from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.audit.tamp_score import assess
from coforobo.control.dex3 import Dex3Skin
from coforobo.control.proprio import SensorBus
from coforobo.env.powder import VERSION, Batch, Powder
from coforobo.env.tamp_scene import assets, compact, scene, surface
from coforobo.physics import SplitStep
from coforobo.teacher.press_net import PERIOD, Release
from coforobo.types import JsonObject, Trace


def verify(folder: Path, weights: Path | None = None) -> JsonObject:
    info = json.loads((folder/'result.json').read_text())
    equipment = assets()
    powder = None
    if info['environment'] == VERSION:
        equipment['environment'] = VERSION
        powder = Powder(Batch(**info['batch']))
    if any(info[k] != v for k, v in equipment.items()) or info['mujoco'] != mj.__version__:
        raise ValueError('Different equipment or solver')
    with np.load(folder/'world.npz') as src:
        log = dict(src)
    if log['interrupted']:
        raise ValueError('Refusing to certify a truncated trace')
    metrics = assess(log, batch=powder.batch if powder else None)
    if any(metrics[k] != info[k] for k in metrics):
        raise ValueError('Report mismatch')
    from coforobo.scene.tool_geometry import refined_record
    model = scene(log['truth'], powder=powder, refined=refined_record(info))
    release = None
    decisions = []
    if info.get('release') == 'learned':
        if not weights or hashlib.sha256(weights.read_bytes()).hexdigest() != info['release_sha256']:
            raise ValueError('Provide the matching --release checkpoint')
        release = Release(weights)
        sensor, skin = SensorBus(model), Dex3Skin(model)
        begin, end = [info['stages_ms'][key] for key in ('press', 'brake')]
    data = mj.MjData(model)
    physics = SplitStep()
    # Only the initial motor configuration is prescribed. Both tools and the base use reset values.
    data.qpos[7:52] = log['qpos'][0, 7:52]
    depth = fill = 0.
    errors = dict(qpos=0., qvel=0., contacts=0., depth=0., digits=0.)
    links = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
    names = [model.geom(g).name for g in range(model.ngeom)]
    digits = ('thumb', 'middle', 'index')
    force = np.empty(6)
    vertical, lateral = [], []
    for i, control in enumerate(log['ctrl']):
        errors['qpos'] = max(errors['qpos'], float(abs(data.qpos-log['qpos'][i]).max()))
        errors['qvel'] = max(errors['qvel'], float(abs(data.qvel-log['qvel'][i]).max()))
        errors['depth'] = max(errors['depth'], float(np.max(abs(depth-log['depth'][i]))))
        if powder:
            powder.apply(model, fill)
        else:
            surface(model, fill, depth)
        if release and begin <= i < end:
            scores = release.observe(sensor.last_tau, sensor.last_touch)
            if (i-begin) % PERIOD == 0:
                decisions.append(scores)
                if bool(scores.argmax()) != (i == end-1):
                    raise ValueError('Release decision mismatch')
        physics.begin(model, data)
        data.ctrl[:] = control
        physics.finish(model, data)
        if release and begin-1 <= i < end:
            sensor.latch(data.sensordata, skin.sample(data))
        loads = dict(tamp_n=0., base_n=0., heel_n=0., park_n=0.)
        pressure = np.zeros(7)
        vector = np.zeros(3)
        hands = np.zeros((2, 3))
        for j in range(data.ncon):
            c = data.contact[j]
            ga, gb = c.geom
            a, b = names[ga], names[gb]
            pair = {a, b}
            if a.startswith(('wood_', 'sleeve_')) or b.startswith(('wood_', 'sleeve_')) or pair & {'handle', 'tamper_knob'}:
                for g in (ga, gb):
                    link = links[g]
                    if '_hand_' in link:
                        side, digit = link.split('_hand_')
                        mj.mj_contactForce(model, data, j, force)
                        hands[int(side == 'right'), digits.index(digit.split('_')[0])] += force[0]
            bed = next((name for name in pair if name.startswith('bed_')), None)
            if 'tamper_base' in pair and not bed and 'mat' not in pair:
                raise ValueError(f'Tamper hit {pair} at {i} ms')
            if 'mat' not in pair and not bed:
                continue
            mj.mj_contactForce(model, data, j, force)
            if bed and 'tamper_base' in pair:
                patch = int(bed.split('_')[1])
                pressure[patch] += force[0]
                loads['tamp_n'] += force[0]
                vector += (1 if b == 'tamper_base' else -1)*c.frame.reshape(3, 3).T @ force[:3]
            elif 'mat' in pair:
                key = {'basket_base': 'base_n', 'heel': 'heel_n', 'tamper_base': 'park_n'}[b if a == 'mat' else a]
                loads[key] += force[0]
        errors['digits'] = max(errors['digits'], float(abs(hands[0]-log['grip_n'][i]).max()),
                               float(abs(hands[1]-log['right_n'][i]).max()))
        if loads['tamp_n'] > .5:
            vertical.append(vector[2])
            lateral.append(np.linalg.norm(vector[:2]))
        errors['contacts'] = max(errors['contacts'], *(float(abs(v-log[k][i])) for k, v in loads.items()))
        errors['contacts'] = max(errors['contacts'], float(abs(log['patch_n'][i]-pressure).max()))
        depth = powder.advance(pressure) if powder else compact(float(np.asarray(depth)), float(loads['tamp_n']))
        fill = log['dose'][i]
    np.testing.assert_allclose(data.qpos, log['end_qpos'], atol=1e-8, rtol=0.)
    if max(errors.values()) > 1e-7 or data.warning.number.any() or not vertical or min(vertical) <= 0:
        raise ValueError(f'Physical mismatch: {errors}')
    if release:
        np.testing.assert_allclose(decisions, log['release_logits'], rtol=0., atol=1e-8)
        if not decisions or np.argmax(decisions[-1]) != 1 or (end-begin-1) % PERIOD:
            raise ValueError('Missing release decision')
    return dict(steps=len(log['ctrl']), errors=errors, task_success=metrics['task_success'],
                grasp=grasp_stats(log),
                release_decisions=len(decisions),
                vertical_peak_N=float(max(vertical)), lateral_peak_N=float(max(lateral)),
                rim_contacts=0, heel_unloaded_ms=int(((log['heel_n'] <= .1) & (log['tamp_n'] > .5)).sum()))


def grasp_stats(log: Trace) -> JsonObject:
    """Use only unassisted transports and actual solver loads, not the commanded pose."""
    result = {}
    for key, index, field, support in [('holder', 55, 'grip_n', 'mat_n'), ('tamper', 62, 'right_n', 'park_n')]:
        z = log['qpos'][:, index]
        off = (z > z[0]+.003) & (log[support] < .1) & (log['fork_n'] < .1) & (log['tamp_n'] < .1)
        loads = log[field]
        count = (loads[off] > .5).sum(1)
        result[key] = dict(air_ms=len(count), fewer_than_two_ms=int((count < 2).sum()),
                           three_ms=int((count == 3).sum()), peak_sum_N=float(loads.sum(1).max()),
                           air_median_sum_N=float(np.median(loads[off].sum(1))) if len(count) else None)
    return result
