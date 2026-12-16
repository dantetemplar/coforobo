"""Torch-free environment worker process for the expert trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from coforobo.expert.env import EnvConfig, ExpertEnv, HybridCell


class PrefixCell(HybridCell):
    replay: np.ndarray | None = None

    def command(self, desired, speed):
        if self.replay is not None:
            return self.replay[len(self.trace['ctrl'])]
        return super().command(desired, speed)


class WindowEnv(ExpertEnv):
    cell_type = PrefixCell

    def window(self, *, phase: str, prefix: str | None = None, **kwargs):
        ref = self.reference
        if phase == 'carry':
            carry = np.flatnonzero(ref.qpos[:, -5]-ref.qpos[0, -5] > .09)
            kwargs['tick'] = max(0, int(carry[0])//100*100 - 1200)
        elif phase == 'grasp':
            kwargs['tick'] = max(0, ref.lift_ms//100*100 - 1200)
        elif phase == 'student':
            if not prefix:
                raise ValueError('Missing student trace')
            self.reset()
            cell = self.cell
            assert isinstance(cell, PrefixCell)
            with np.load(prefix) as record:
                idx = kwargs['index']
                t = int(record['ticks'][idx])
                goal = self.initial.copy()
                cell.replay = record['ctrl']
                for cmd in record['commands'][:t]:
                    goal[cell.pos] = cmd
                    if error := cell.step(goal):
                        raise ValueError(f'Prefix divergence: {error}')
                np.testing.assert_array_equal(cell.data.qpos, record['q'][idx])
                np.testing.assert_array_equal(cell.data.qvel, record['dq'][idx])
                cell.replay = None
            self.tick = t
            self.end_tick = min(ref.length,t+kwargs['horizon_steps']*self.cfg.control_steps)
            return dict(tick=t,verified=True)
        elif phase != 'slice':
            raise ValueError(phase)
        return self.reset(**kwargs)[1]


class ExpertSession:
    """One resettable station, shared by local CUDA and spawned CPU workers."""
    def __init__(self, path, config, contact=None):
        self.config = EnvConfig(**config)
        self.contact = contact
        self.open(path)

    def open(self, path):
        if self.contact:
            from coforobo.expert.contact import ContactEnv
            self.env = ContactEnv(path,self.config,**self.contact)
        else:
            self.env = WindowEnv(path,self.config)
        self.path = path

    def reset(self, params):
        payload = dict(params)
        if 'ref_path' in payload:
            path = payload.pop('ref_path')
            if path != self.path:
                self.open(path)
            info = self.env.window(**payload)
            info.update(name=Path(path).stem,phase=payload['phase'],seed=self.env.domain.seed)
        else:
            _, info = self.env.reset(**payload)
        return *self.env.observe(), info


def worker(conn, ref_path: str, env_cfg_dict: dict, contact=None) -> None:
    try:
        session = ExpertSession(ref_path, env_cfg_dict, contact)
        conn.send(('ready', None))
        while True:
            cmd, payload = conn.recv()
            if cmd == 'reset':
                conn.send(('ok', session.reset(payload)))
            elif cmd == 'step':
                conn.send(('ok', session.env.step(payload)))
            elif cmd == 'close':
                break
            else:
                raise ValueError('Unknown worker command')
    except Exception as exc:
        conn.send(('error', repr(exc)))
    finally:
        conn.close()
