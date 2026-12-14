"""Independent native contact sensors during motor replay of the archived demos.

The original MuJoCo gate uses the 1 kHz sum of contact normals. Compare that
with the magnitude of the 20 ms mean world wrench's force component, including
friction, as measured in the WBC task. Never change a controller or its score.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.night.audit_stream import audit, require
from coforobo.world.pickup import SCENE
from coforobo.world.robot import OUT

CONTACTS = [('fork', 'basket_base', 'fork', 12.), ('button', 'finger_pad', 'cap', 6.)]


def describe(normal, vectors, limit):
    normal = np.asarray(normal)
    vectors = np.asarray(vectors)
    require(normal.ndim == 1 and len(normal) > 0 and len(normal) % 20 == 0
            and vectors.shape == (len(normal), 3) and np.isfinite(vectors).all()
            and np.isfinite(normal).all(), 'Expected complete 20 ms windows')
    mean = vectors.reshape(-1, 20, 3).mean(1)
    magnitude = np.linalg.norm(mean, axis=1)
    peak = int(magnitude.argmax())
    return dict(limit_N=limit, normal_peak_N=float(normal.max()),
                vector_1ms_peak_N=float(np.linalg.norm(vectors, axis=1).max()),
                vector_20ms_peak_N=float(magnitude[peak]), peak_window_start_ms=peak*20,
                vector_at_peak_N=mean[peak].tolist(),
                over_limit_ms=int(np.count_nonzero(magnitude > limit)*20))


class ForceTrace:
    def __init__(self):
        spec = mj.MjSpec.from_file(str(SCENE))
        geom = mj.mjtObj.mjOBJ_GEOM
        for name, tool, fixture, _ in CONTACTS:
            # mjlab ContactSensor: data bit 1 = force, reduction 3 = netforce,
            # one slot. This sensor is for independent scoring only.
            spec.add_sensor(name='audit_'+name, type=mj.mjtSensor.mjSENS_CONTACT,
                            objtype=geom, objname=tool, reftype=geom, refname=fixture,
                            intprm=[2, 3, 1])
        self.model = spec.compile()
        self.pairs = {(self.model.geom(tool).id, self.model.geom(fixture).id): i
                      for i, (_, tool, fixture, _) in enumerate(CONTACTS)}
        self.sensor_ids = [self.model.sensor('audit_'+row[0]).id for row in CONTACTS]
        self.normal, self.measured, self.manual = [], [], []
        self.wrench = np.zeros(6)
        self.max_normal_error = 0.

    def sample(self, data, fork_n, pad_n):
        normal, manual = np.zeros(2), np.zeros((2, 3))
        for i, c in enumerate(data.contact):
            a, b = c.geom
            channel = self.pairs.get((a, b))
            sign = 1.
            if channel is None:
                channel = self.pairs.get((b, a))
                if channel is None:
                    continue
                sign = -1.
            mj.mj_contactForce(self.model, data, i, self.wrench)
            normal[channel] += self.wrench[0]
            # Native sensor points from primary to secondary. Reversing the
            # entire vector leaves all reported magnitudes unchanged.
            manual[channel] += sign * (c.frame.reshape(3, 3).T @ self.wrench[:3])
        self.normal.append(normal)
        self.manual.append(manual)
        self.measured.append(np.stack([data.sensor(j).data for j in self.sensor_ids]))
        self.max_normal_error = max(self.max_normal_error, float(abs(normal-[fork_n, pad_n]).max()))

    def summary(self):
        normal, measured = np.asarray(self.normal), np.asarray(self.measured)
        require(len(normal) == 28200, 'Missing replay measurements')
        require(self.max_normal_error < 1e-6, 'Normal load differs from archive')
        np.testing.assert_allclose(measured, self.manual, atol=1e-8, rtol=0.)
        return dict(samples=len(normal), max_normal_error_N=self.max_normal_error,
                    max_vector_error_N=float(np.max(np.abs(measured-self.manual))),
                    **{name: describe(normal[:, i], measured[:, i], limit)
                       for i, (name, _, _, limit) in enumerate(CONTACTS)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = {}
    for key in ('demo_v1', 'demo_cuda'):
        trace = ForceTrace()
        report = audit(OUT / 'night' / (key+'.npz'), forces=trace)
        results[key] = trace.summary()
        print(key, 'physics error', report['replay_max_error'], results[key])
    if args.output:
        with args.output.open('x') as out:
            json.dump(results, out, indent=2, allow_nan=False)
