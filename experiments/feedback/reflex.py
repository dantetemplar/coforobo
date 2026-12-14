"""500 Hz local feedback. No object, push, phase, score or timer inputs."""
import hashlib
from pathlib import Path

import numpy as np

PERIOD = 2  # plant substeps per decision
AXES = np.array([4, 5, 10, 11, 13, 14, 25, 26, 28, 30])
LIMIT = np.array([.008, .012, .008, .012, .005, .006, .015, .012, .013, .013])
SIZE = 22


class Reflex:
    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float).copy()
        if self.weights.shape != (SIZE,) or not np.isfinite(self.weights).all():
            raise ValueError('Invalid reflex weights')
        self.last = np.zeros(len(AXES))
        self.pressure = np.zeros(3)
        self.velocity = np.zeros(2)
        self.trace = []
        self.substep = 0  # divider only, not a feature
        self.digest = hashlib.sha256(self.weights.tobytes()).hexdigest()

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if data['period'] != PERIOD:
                raise ValueError('Different reflex cadence')
            return cls(data['weights'])

    def update(self, cells, imu):
        # Pressure innovation relative to recent contact, plus its magnitude.
        pressure = cells[:21].reshape(3, 7).sum(1)
        innovation = (pressure-self.pressure)/4.
        self.pressure += .14*(pressure-self.pressure)
        sense = np.r_[innovation, np.linalg.norm(innovation)]
        # Odd-symmetric feedback for roll and pitch. Shared ankle targets
        # move both feet in concert. The original 1 kHz balance loop stays active.
        omega = imu[:, 4:6].mean(0)
        self.velocity += .18*(omega-self.velocity)
        body = np.stack((imu[0, 4:6], imu[1, 4:6], self.velocity))/.10
        leg, waist = self.weights[:6].reshape(2, 3) @ body
        fingers = self.weights[6:].reshape(4, 4) @ sense
        request = np.tanh(np.r_[leg, leg, waist, fingers])*LIMIT
        self.last += .55*(request-self.last)
        return self.last

    def apply(self, packet, command):
        if self.substep == 0:
            self.update(packet.touch[0], packet.imu)
            self.trace.append(self.last.copy())
        self.substep = (self.substep+1) % PERIOD
        result = command.copy()
        result[AXES] += self.last
        return result
