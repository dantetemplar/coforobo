"""Optional 50 Hz grip anomaly refusal, using only the H2 left hand encoders.

This stops a simulated trial. It is not a physical emergency stop or a force
limiter. No scene, contact measurements, elapsed time or actor phase input.
"""
import numpy as np


class GripGuard:
    def __init__(self):
        self.bad = 0
        self.tripped = False

    def update(self, target, measured):
        """Use the just-completed command and its post-step measurement."""
        target = np.asarray(target, dtype=float)
        measured = np.asarray(measured, dtype=float)
        if (target.shape != (7,) or measured.shape != (7,) or not np.isfinite(target).all()
                or not np.isfinite(measured).all()):
            raise ValueError('Expected seven finite finger target/encoder pairs')
        # The middle and index proximal joints flex in the negative direction.
        # Both should resist closure against the handle to a similar extent.
        middle = measured[3] - target[3]
        index = measured[5] - target[5]
        weak = min(middle, index)
        uneven = 2 * weak < max(middle, index)
        suspicious = target[1] > .125 and (weak < .005 or uneven)
        self.bad = self.bad + 1 if suspicious else 0
        self.tripped |= self.bad >= 3
        return self.tripped


def first_warning_ms(actions, qpos_before, terminal_hand=None):
    """Replay available paired samples. Older traces lack the last measurement."""
    if (actions.ndim != 2 or actions.shape[1] != 45 or not len(actions)
            or qpos_before.shape != (len(actions), 60)):
        raise ValueError('Unexpected WBC telemetry shape')
    guard = GripGuard()
    for i, joints in enumerate(qpos_before[1:, 31:38]):
        if guard.update(actions[i, 24:31], joints):
            return (i+1)*20
    if terminal_hand is not None and guard.update(actions[-1, 24:31], terminal_hand):
        return len(actions)*20
    return None


def replay(path):
    with np.load(path, allow_pickle=False) as data:
        if float(data['dt']) != .02:
            raise ValueError('Expected 50 Hz WBC log')
        return first_warning_ms(data['actions'], data['qpos_before'], data.get('terminal_hand'))
