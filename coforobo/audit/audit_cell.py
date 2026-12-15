"""Re-simulate H2 controls, including loading, the full loose grid and sensor causality."""


from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from coforobo.audit.cell_score import assess
from coforobo.audit.check_shell import measure
from coforobo.control.proprio import Packet
from coforobo.env.cell import Cell, restore_domain
from coforobo.types import JsonObject
from coforobo.util import digest


def verify_pi(folder: Path, info: JsonObject) -> None:
    raise RuntimeError('Legacy MCP operator audit removed')

def verify(folder: Path) -> JsonObject:
    info = json.loads((folder/'result.json').read_text())
    if not info['eligible'] or info['status'] != 'done':
        raise ValueError('Not a candidate demonstration')
    if info['source'] in ('pi-mcp-ik', 'pi-decision-replay'):
        verify_pi(folder, info)
    if info['source'] != 'privileged-ik':
        raise ValueError('Unverified teacher')
    domain = restore_domain(info)
    with np.load(folder/'world.npz') as src, np.load(folder/'telemetry.npz') as sensors:
        w = dict(src)
        telemetry = {key: sensors[key] for key in (*Packet.__annotations__, 'desired', 'command')}
    checked = assess(w, info)
    if any(v != info[k] for k, v in checked.items()):
        raise ValueError('Score differs on recomputation')
    m, bed = domain.build()
    initial = m.qpos0.copy()
    initial[7:52] = w['qpos'][0, 7:52]
    c = Cell(domain, m, bed, initial)
    n = len(w['ctrl'])
    goals = telemetry['desired']
    if goals.shape != (n, 45) or not np.isfinite(goals).all() or abs(np.diff(goals, axis=0)).max() > .004:
        raise ValueError('Invalid target trajectory')
    np.testing.assert_array_equal(np.clip(telemetry['command'], *m.actuator_ctrlrange.T), w['ctrl'])
    np.testing.assert_array_equal(goals[0], initial[c.pos])
    # The independent replay bypasses the controller and never uses any tool pose from the trace.
    raw = []

    def recorded(desired: np.ndarray, speed: np.ndarray) -> np.ndarray:
        raw.append(c.bus.read(c.data.sensordata))
        return w['ctrl'][len(raw)-1]

    c.command = recorded
    target = initial.copy()
    for goal in goals:
        target[c.pos] = goal
        error = c.step(target.copy())
        if error:
            raise ValueError(error)
    if c.return_tick != info['return_tick'] or len(raw) != n:
        raise ValueError('Event or sample count changed')
    errors = {}
    for k, v in {**c.trace, 'fields': c.fields, 'loose': bed.h, 'spill': bed.lost,
                 'end_qpos': c.data.qpos, 'end_qvel': c.data.qvel}.items():
        actual = np.asarray(v)
        if actual.shape != w[k].shape:
            raise ValueError('Physics length mismatch: '+k)
        errors[k] = float(np.max(np.abs(actual.astype(float)-w[k])))
    if domain.peaks:
        touch = np.flatnonzero(w['tamp_n'] > 0.)[0]
        # At first contact the loose field is still uncompressed. Compare the
        # local pressure envelope to the highest visible cell before the step.
        if abs(w['initial_height'].max()-w['fields'][touch//100].max()) > .0001:
            raise ValueError('Grid and contact envelope disagree')
    for k in Packet.__annotations__:
        actual = np.stack([getattr(p, k) for p in raw])
        if telemetry[k].shape != actual.shape:
            raise ValueError('Packet length mismatch: '+k)
        errors[k] = float(np.max(np.abs(actual-telemetry[k])))
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1e-8:
        raise ValueError(f'Physics or observation mismatch: {errors}')
    stages = info['stages']
    times = [stages[k]+dt for k, dt in [('pickup', 1250), ('reach', 1500), ('withdraw', 1100),
             ('lower', 1000), ('lift_tamper', 900), ('center', 900), ('vertical', 900),
             ('press', 350), ('brake', 0), ('unload', 140), ('back', 1100), ('park', 800)]]
    shell = measure(folder, times)
    if any(side not in shell or shell[side]['max_gap_mm'] > .25 or shell[side]['max_inside_mm'] > .5
           for side in ('left', 'right')):
        raise ValueError(f'Visible surface discrepancy: {shell.get("left")}, {shell.get("right")}')
    return dict(steps=n, errors=errors, shell=shell, pi=None,
                inputs={k: digest(folder/k) for k in ['world.npz', 'telemetry.npz', 'result.json']})
