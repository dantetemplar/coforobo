"""Re-simulate H2 controls, including loading, the full loose grid and sensor causality."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.cell import Cell, Domain, VERSION, PREVIOUS
from experiments.common.cell_teacher import save
from experiments.common.cell_score import assess
from experiments.common.check_shell import measure
from experiments.common.proprio import Packet


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def restore_domain(info):
    if info['environment'] not in (PREVIOUS, VERSION) or info['mujoco'] != mj.__version__:
        raise ValueError('Cell or solver changed')
    from experiments.common.powder import Batch
    args = info['domain']
    return Domain(**dict(args, batch=Batch(**args['batch']), peaks=info['environment'] == VERSION))


def verify_pi(folder, info):
    from mcp_flow.cell import MODEL
    sessions = list((folder.parent/'sessions').glob('*.jsonl'))
    if len(sessions) != 1:
        raise ValueError('Missing unique operator session')
    rows = [json.loads(line) for line in sessions[0].read_text().splitlines()]
    models = {r['provider']+'/'+r['modelId'] for r in rows if r['type'] == 'model_change'}
    thinking = {r['thinkingLevel'] for r in rows if r['type'] == 'thinking_level_change'}
    decisions = [r['message'] for r in rows if r.get('message', {}).get('role') == 'assistant']
    if models != {MODEL} or thinking != {'low'} or not decisions or any(
            m['provider']+'/'+m['model'] != MODEL for m in decisions):
        raise ValueError('Unexpected Pi model')
    actions = [c['arguments'] for m in decisions for c in m['content']
               if c['type'] == 'toolCall' and c['name'] == 'mcp__h2__act']
    if [[a['kind'], a['value']] for a in actions] != info['actions']:
        raise ValueError('Pi decisions differ from executed requests')
    return dict(model=MODEL, thinking='low', actions=len(actions))


def verify(folder):
    info = json.loads((folder/'result.json').read_text())
    if not info['eligible'] or info['status'] != 'done':
        raise ValueError('Not a candidate demonstration')
    pi = verify_pi(folder, info) if info['source'] in ('pi-mcp-ik', 'pi-decision-replay') else None
    if not pi and info['source'] != 'privileged-ik':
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

    def recorded(desired, speed):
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
    return dict(steps=n, errors=errors, shell=shell, pi=pi,
                inputs={k: digest(folder/k) for k in ['world.npz', 'telemetry.npz', 'result.json']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    result = verify(args.folder)
    save(args.folder/'audit.json', result)
    print(result['steps'], max(result['errors'].values()), result['shell']['left'], result['shell']['right'])
