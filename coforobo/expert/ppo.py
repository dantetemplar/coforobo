"""PPO trainer and multiprocess vector wrapper for the Stage 1b expert."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from coforobo.expert.env import EnvConfig
from coforobo.expert.policy import ActorCritic, NetConfig, RunningNorm, save_policy
from coforobo.expert.reference import Reference
from coforobo.expert.worker import ExpertSession, worker
from coforobo.physics import policy_device


@dataclass
class PPOConfig:
    total_iterations: int = 100
    rollout_steps: int = 256
    num_envs: int = 8
    gamma: float = .995
    gae_lambda: float = .95
    clip: float = .2
    lr: float = 5e-5
    epochs: int = 4
    minibatch: int = 512
    entropy: float = 1e-5
    value_coef: float = .5
    max_grad_norm: float = .5
    hidden: int = 256
    log_std: float = -2.
    min_horizon: int = 100
    max_horizon: int = 300
    noise_max: float = .002
    vel_noise_max: float = .01
    seed: int = 0
    save_every: int = 10
    push_prob: float = .25
    push_strength: float = 1.
    warmup_iterations: int = 40
    target_kl: float = .03
    contact_prior: str | None = None
    contact_boost: float = 0.


class VecExpert:
    def __init__(self, ref_paths: list[Path], n: int, env_cfg: EnvConfig, contact=None) -> None:
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        cfg = asdict(env_cfg)
        self.n = n
        self.sessions = []
        if policy_device().startswith('cuda'):
            # A CUDA context per process duplicates kernels and exhausts VRAM.
            # Heterogeneous stations still need separate graphs and host judges.
            self.sessions = [ExpertSession(str(ref_paths[i % len(ref_paths)]),cfg,contact) for i in range(n)]
            return
        for i in range(n):
            parent, child = ctx.Pipe()
            path = ref_paths[i % len(ref_paths)]
            proc = ctx.Process(target=worker, args=(child, str(path), dict(cfg), contact), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
        for conn in self.conns:
            status, payload = conn.recv()
            if status != 'ready':
                self.close()
                raise RuntimeError('Worker failed to start: ' + str(payload))

    def _recv(self, conn):
        status, payload = conn.recv()
        if status != 'ok':
            raise RuntimeError('Worker error: ' + str(payload))
        return payload

    def reset_all(self, params: list[dict]):
        if self.sessions:
            results = [s.reset(p) for s,p in zip(self.sessions,params,strict=True)]
        else:
            for conn, p in zip(self.conns, params, strict=True):
                conn.send(('reset', p))
            results = [self._recv(c) for c in self.conns]
        obs = np.stack([r[0] for r in results]).astype(np.float32)
        priv = np.stack([r[1] for r in results]).astype(np.float32)
        infos = [r[2] for r in results]
        return obs, priv, infos

    def reset_one(self, i: int, params: dict):
        if self.sessions:
            obs, priv, info = self.sessions[i].reset(params)
        else:
            self.conns[i].send(('reset', params))
            obs, priv, info = self._recv(self.conns[i])
        return obs.astype(np.float32), priv.astype(np.float32), info

    def step(self, actions: np.ndarray):
        if self.sessions:
            results = [s.env.step(np.asarray(a,dtype=np.float64)) for s,a in zip(self.sessions,actions,strict=True)]
        else:
            for conn, a in zip(self.conns, actions, strict=True):
                conn.send(('step', np.asarray(a, dtype=np.float64)))
            results = [self._recv(c) for c in self.conns]
        obs = np.stack([r[0] for r in results]).astype(np.float32)
        priv = np.stack([r[1] for r in results]).astype(np.float32)
        rewards = np.array([r[2] for r in results], dtype=np.float32)
        dones = np.array([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        return obs, priv, rewards, dones, infos

    def close(self) -> None:
        self.sessions.clear()
        for conn in self.conns:
            try:
                conn.send(('close', None))
            except Exception:
                pass
        for proc, conn in zip(self.procs, self.conns, strict=True):
            proc.join(timeout=5.)
            if proc.is_alive():
                proc.terminate()
            conn.close()


def sample_reset(ref: Reference, rng: np.random.Generator, ppo: PPOConfig,
                 substeps: int, warm: float = 1.) -> dict:
    horizon = int(rng.integers(ppo.min_horizon, ppo.max_horizon+1))
    last = max(0, ref.length - horizon*substeps)
    tick = int(rng.integers(0, last+1))
    # Sample actual event neighbourhoods as well as uniform RSI and empty starts.
    p = rng.random()
    if p < .1:
        tick = 0
    elif p < .55 and ref.stages:
        event = int(rng.choice(list(ref.stages.values())))
        tick = min(last, max(0, event-int(rng.integers(1, horizon+1))*substeps))
    tick = tick//100*100
    pushes = []
    if rng.random() < ppo.push_prob*warm:
        angle = rng.uniform(-np.pi, np.pi)
        mag = ppo.push_strength*rng.uniform(.5, 1.)
        pushes.append(dict(at=int(rng.integers(0, max(1, horizon//2)))*substeps,
                           duration=40, body=str(rng.choice(['left_hand_mount', 'right_hand_mount'])),
                           force=[mag*np.cos(angle), mag*np.sin(angle), 0.]))
    jitter = warm if tick == 0 else 0.
    return dict(tick=tick, horizon_steps=horizon, noise=jitter*ppo.noise_max,
                vel_noise=jitter*ppo.vel_noise_max, pushes=pushes, seed=int(rng.integers(2**31)))


def gae(rewards, values, next_values, terminal, done, gamma, lam):
    # Bootstrap the actual last observation of a time-limited slice, but never
    # let its advantage include rewards from the following reset.
    delta = rewards + gamma*next_values*(1.-terminal) - values
    adv = delta.copy()
    for t in reversed(range(len(delta)-1)):
        adv[t] += gamma*lam*(1.-done[t])*adv[t+1]
    return adv


def _as_tensor(x: np.ndarray, device: str = 'cpu') -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def train(ref_paths: list[Path], out_dir: Path, ppo: PPOConfig,
          env_cfg: EnvConfig | None = None, *, windows: list[list[dict]] | None = None) -> Path:
    if windows is not None:
        validate_windows(ref_paths, ppo, windows)
    elif not ref_paths or not (1 <= len(ref_paths) <= ppo.num_envs):
        raise ValueError('Need at least one environment per reference')
    if min(ppo.total_iterations, ppo.rollout_steps, ppo.minibatch, ppo.epochs, ppo.save_every) < 1:
        raise ValueError('Invalid training schedule')
    if not 1 <= ppo.min_horizon <= ppo.max_horizon:
        raise ValueError('Invalid horizon')
    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / 'config.json').write_text(json.dumps(dict(ppo=asdict(ppo), env=asdict(env_cfg or EnvConfig())), indent=2))
    log_path = out_dir / 'train.log'
    ref_paths = [Path(p) for p in ref_paths]
    if windows is None:
        refs = [Reference(p) for p in ref_paths]
        env_for = [refs[i % len(refs)] for i in range(ppo.num_envs)]
        initial = ref_paths
    else:
        # Only the workers hold the current shard of large physical traces.
        env_for = []
        initial = [Path(p['ref_path']) for p in windows[0]]
        (out_dir/'windows.json').write_text(json.dumps(windows,indent=2))
    env_cfg = env_cfg or EnvConfig()
    contact = dict(prior=ppo.contact_prior,boost=ppo.contact_boost) if ppo.contact_prior else None
    vec = VecExpert(initial, ppo.num_envs, env_cfg, contact)
    try:
        return _train(vec, env_for, ppo, env_cfg, ref_paths, out_dir, log_path, windows)
    finally:
        vec.close()


def validate_windows(ref_paths, ppo, windows):
    """One fixed-length slice per worker per update; reject missing or extra scenes."""
    if (ppo.num_envs < 1 or not ref_paths or len(windows) != ppo.total_iterations or not windows
            or any(len(row) != ppo.num_envs for row in windows)):
        raise ValueError('Wrong window schedule shape')
    if any(p['horizon_steps'] != ppo.rollout_steps for row in windows for p in row):
        raise ValueError('Each scheduled window must span one rollout')
    if {p['ref_path'] for row in windows for p in row} != {str(p) for p in ref_paths}:
        raise ValueError('Schedule must use exactly the requested references')


def _train(vec, env_for, ppo, env_cfg, ref_paths, out_dir, log_path, windows=None):
    rng = np.random.default_rng(ppo.seed)
    torch.manual_seed(ppo.seed)
    # Discover dimensions from a first reset.
    params = windows[0] if windows else [sample_reset(env_for[i], rng, ppo, env_cfg.control_steps,
                           warm=0.)
              for i in range(ppo.num_envs)]
    obs, priv, infos = vec.reset_all(params)
    obs_dim, priv_dim = obs.shape[1], priv.shape[1]
    metadata = dict(controller='hybrid-v1')
    act_dim = 29
    if ppo.contact_prior:
        from coforobo.expert.contact import N_ACTIONS
        act_dim = N_ACTIONS
        metadata = dict(controller='contact-v3',boost=ppo.contact_boost,
                        prior_sha256=hashlib.sha256(Path(ppo.contact_prior).read_bytes()).hexdigest())
    net_cfg = NetConfig(obs_dim=obs_dim, priv_dim=priv_dim, act_dim=act_dim,
                        hidden=ppo.hidden, log_std=ppo.log_std)
    device = policy_device()
    model = ActorCritic(net_cfg).to(device)
    obs_norm = RunningNorm(obs_dim)
    priv_norm = RunningNorm(priv_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo.lr, eps=1e-5)
    T, N = ppo.rollout_steps, ppo.num_envs
    start = time.time()
    ep_returns = np.zeros(N, dtype=np.float64)
    physics_steps = 0
    def log(line: str) -> None:
        with log_path.open('a') as f:
            f.write(line + '\n')
        print(line, flush=True)
    log('start obs_dim=%d priv_dim=%d act_dim=%d envs=%d' % (obs_dim, priv_dim, act_dim, N))
    for iteration in range(1, ppo.total_iterations + 1):
        if windows and iteration > 1:
            # GAE bootstraps the last transition before changing scenes.
            obs, priv, infos = vec.reset_all(windows[iteration-1])
            ep_returns.fill(0.)
        if windows:
            log(json.dumps(dict(window=iteration,starts=infos)))
        warm = min(1., (iteration - 1) / max(1, ppo.warmup_iterations))
        task_sum = 0.
        b_obs = np.zeros((T, N, obs_dim), dtype=np.float32)
        b_priv = np.zeros((T, N, priv_dim), dtype=np.float32)
        b_next_obs = np.zeros_like(b_obs)
        b_next_priv = np.zeros_like(b_priv)
        b_u = np.zeros((T, N, act_dim), dtype=np.float32)
        b_logp = np.zeros((T, N), dtype=np.float32)
        b_value = np.zeros((T, N), dtype=np.float32)
        b_reward = np.zeros((T, N), dtype=np.float32)
        b_terminal = np.zeros((T, N), dtype=np.float32)
        b_done = np.zeros_like(b_terminal)
        finished_returns = []
        track_hist, err_hist, hand_hist, fail_count = [], [], [], 0
        fail_hist: dict[str, int] = {}
        for t in range(T):
            obs_norm.update(obs)
            priv_norm.update(priv)
            obs_n = obs_norm(obs)
            priv_n = priv_norm(priv)
            x = _as_tensor(obs_n,device)
            p = _as_tensor(priv_n,device)
            with torch.no_grad():
                action, u, logp, value, entropy = model.sample(x, p)
            actions = action.cpu().numpy()
            next_obs, next_priv, rewards, dones, infos = vec.step(actions)
            b_obs[t] = obs_n
            b_priv[t] = priv_n
            b_next_obs[t] = obs_norm(next_obs)
            b_next_priv[t] = priv_norm(next_priv)
            b_u[t] = u.cpu().numpy()
            b_logp[t] = logp.cpu().numpy()
            b_value[t] = value.cpu().numpy()
            b_reward[t] = rewards
            terminal = np.array([bool(i.get('terminal')) for i in infos], dtype=bool)
            b_terminal[t] = terminal
            b_done[t] = dones
            ep_returns += rewards
            for i, info in enumerate(infos):
                physics_steps += info['substeps']
                task_sum += info['r_task']
                track_hist.append(info['r_track'])
                err_hist.append(info.get('err2', 0.))
                hand_hist.append(info.get('r_hand', 0.))
                if info.get('failure'):
                    fail_count += 1
                    key = str(info['failure']).split(' at ')[0]
                    fail_hist[key] = fail_hist.get(key, 0) + 1
                if dones[i]:
                    finished_returns.append(float(ep_returns[i]))
                    ep_returns[i] = 0.
                    if windows and t == T-1:
                        continue
                    new_params = (dict(tick=0, horizon_steps=T-t-1) if windows else
                                  sample_reset(env_for[i], rng, ppo, env_cfg.control_steps, warm))
                    o, pr, _ = vec.reset_one(i, new_params)
                    next_obs[i], next_priv[i] = o, pr
            obs = next_obs
            priv = next_priv
        with torch.no_grad():
            x_next = _as_tensor(b_next_obs.reshape(-1, obs_dim),device).reshape(T, N, -1)
            p_next = _as_tensor(b_next_priv.reshape(-1, priv_dim),device).reshape(T, N, -1)
            next_value = model.value(x_next, p_next).cpu().numpy()
        values, rewards = b_value, b_reward
        adv = gae(rewards, values, next_value, b_terminal, b_done, ppo.gamma, ppo.gae_lambda)
        ret = adv + values
        x_all = torch.as_tensor(b_obs.reshape(-1, obs_dim), dtype=torch.float32, device=device)
        p_all = torch.as_tensor(b_priv.reshape(-1, priv_dim), dtype=torch.float32, device=device)
        u_all = torch.as_tensor(b_u.reshape(-1, act_dim), dtype=torch.float32, device=device)
        logp_old = torch.as_tensor(b_logp.reshape(-1), dtype=torch.float32, device=device)
        adv_all = torch.as_tensor(adv.reshape(-1), dtype=torch.float32, device=device)
        ret_all = torch.as_tensor(ret.reshape(-1), dtype=torch.float32, device=device)
        if adv_all.numel() > 1:
            adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
        batch = adv_all.numel()
        idx = np.arange(batch)
        clip_fracs, kls = [], []
        stop = False
        for _ in range(ppo.epochs):
            rng.shuffle(idx)
            for start_i in range(0, batch, ppo.minibatch):
                mb = torch.as_tensor(idx[start_i:start_i + ppo.minibatch], device=device)
                logp, val, ent = model.evaluate_actions(x_all[mb], p_all[mb], u_all[mb])
                diff = logp.detach() - logp_old[mb]
                approx_kl = float((diff.exp()-1.-diff).mean())
                if ppo.target_kl and approx_kl > ppo.target_kl:
                    stop = True
                    break
                ratio = torch.exp(logp - logp_old[mb])
                surr1 = ratio * adv_all[mb]
                surr2 = torch.clamp(ratio, 1. - ppo.clip, 1. + ppo.clip) * adv_all[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = .5 * ((val - ret_all[mb]) ** 2).mean()
                loss = policy_loss + ppo.value_coef * value_loss - ppo.entropy * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), ppo.max_grad_norm)
                optimizer.step()
                with torch.no_grad():
                    clip_fracs.append(float(((ratio - 1.).abs() > ppo.clip).float().mean()))
                    kls.append(approx_kl)
            if stop:
                break
        model.eval()
        stats = dict(iter=iteration, physics_steps=physics_steps, task=task_sum/(T*N),
                     reward=float(rewards.mean()),
                     r_track=float(np.mean(track_hist)),
                     err2=float(np.mean(err_hist)),
                     r_hand=float(np.mean(hand_hist)),
                     episodes=len(finished_returns), fail_rate=fail_count / max(1, len(finished_returns)),
                     returns=float(np.mean(finished_returns)) if finished_returns else 0.,
                     clip=float(np.mean(clip_fracs)), kl=float(np.mean(kls)) if kls else 0.,
                     fails=dict(sorted(fail_hist.items(), key=lambda kv: -kv[1])[:4]),
                     elapsed=round(time.time() - start, 1))
        model.train()
        log(json.dumps(stats))
        if iteration % ppo.save_every == 0 or iteration == ppo.total_iterations:
            path = out_dir / ('checkpoint_%04d.pt' % iteration)
            save_policy(path, model, obs_norm, priv_norm,
                        dict(iteration=iteration, refs=sorted({p['ref_path'] for row in windows[:iteration]
                                                               for p in row}) if windows else [str(p) for p in ref_paths],
                             stats=stats,
                             env=asdict(env_cfg), training_device=device, **metadata))
            latest = path
    return latest
