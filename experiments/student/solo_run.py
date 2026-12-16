"""Whole episodes only, from park to termination, for the single expert."""
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import asdict

import numpy as np

from coforobo.audit.bare_score import evaluate
from coforobo.env.bare import BareStation
from coforobo.expert.solo import Solo
from coforobo.scene.grind import CycleError
from experiments.student.physical import history
from experiments.student.press_run import interpolate, observe, plant, replay


def episode(path, seed, *, sample=False, blind=False):
    if sample and not 0 <= seed < 10**9:
        raise ValueError('Reserved seed range')
    domain = asdict(BareStation.draw(seed))
    c,q = plant(domain)
    actor = Solo(path)
    c.alignment_servo = actor.servo
    stereo = observe(c)
    moves = deque(c.prev.copy() for _ in range(c.domain.rgb_lag_ms))
    sensor_rng = np.random.default_rng([seed,312])
    rng = np.random.default_rng([seed,734]) if sample else None
    features, settings = [], {}
    failure = None
    for _ in range(61000):
        if not moves:
            if actor.code is None:
                actor.observe(stereo,blind=blind)
            obs = history(c,sensor_rng).numpy()
            goals, record = actor.act(c.prev,obs[-266:-221],obs[-111:-45],rng)
            settings[len(c.commands)] = actor.servo.g
            features.append(record)
            moves.extend(interpolate(c,goals))
        q[c.pos] = moves.popleft()
        try:
            failure = c.step(q)
        except (ValueError,CycleError,FloatingPointError) as exc:
            failure = str(exc)
        if failure:
            break
    audit = evaluate(c,failure)
    passed = bool(audit['physical'] and len(c.commands)==61000)
    if passed and not sample:
        replay(domain,c,actor.servo.a,asdict(actor.gains),settings=settings)
    ids,phi,x,eps = map(np.stack,zip(*features,strict=True))
    info = dict(seed=seed,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                sample=sample,blind=blind,decisions=len(ids),steps=len(c.commands),audit=audit,
                passed=passed,replayed=passed and not sample,reward=int(passed),
                key_digest=hashlib.sha256(ids[:,0].astype('<i4').tobytes()).hexdigest())
    return info, dict(ids=ids,phi=phi,x=x,eps=eps)
