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


def worker(conn, ref_path: str, env_cfg_dict: dict, contact=None) -> None:
    def make(path):
        if contact:
            from coforobo.expert.contact import ContactEnv
            return ContactEnv(path,EnvConfig(**env_cfg_dict),**contact)
        return WindowEnv(path, EnvConfig(**env_cfg_dict))

    try:
        env = make(ref_path)
        conn.send(('ready', None))
        while True:
            cmd, payload = conn.recv()
            if cmd == 'reset':
                if 'ref_path' in payload:
                    path = payload.pop('ref_path')
                    if path != ref_path:
                        ref_path = path
                        env = make(path)
                    info = env.window(**payload)
                    info.update(name=Path(path).stem,phase=payload['phase'],seed=env.domain.seed)
                else:
                    _, info = env.reset(**payload)
                conn.send(('ok', (*env.observe(), info)))
            elif cmd == 'step':
                obs, priv, reward, done, info = env.step(payload)
                conn.send(('ok', (obs, priv, reward, done, info)))
            elif cmd == 'close':
                break
            else:
                raise ValueError('Unknown worker command')
    except Exception as exc:
        conn.send(('error', repr(exc)))
    finally:
        conn.close()
