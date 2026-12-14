"""Install the sensor-only correction below the BC targets; retain both streams."""
import numpy as np
import torch

from experiments.bare.heel_net import Servo
from experiments.common.support_net import Support


def install(cell, path, *, hand=None):
    layout = torch.load(path,weights_only=True,map_location='cpu').get('layout','scalar')
    if layout not in ('scalar','vector'):
        raise ValueError('Unknown support controller')
    servo = Support(path) if layout=='vector' else Servo(path)
    right = None
    digits = [39,42]
    if hand:
        from experiments.common.compress_net import load_hand
        from experiments.grip.refined_hand import RefinedHand
        right = load_hand(hand)
        if isinstance(right,RefinedHand):
            digits = [39,41,42,43]
    original = cell.command
    nominal = []
    lo,hi = cell.model.actuator_ctrlrange.T

    def adjusted(desired,speed):
        nominal.append(desired.copy())
        if cell.controller.history:
            last = cell.controller.history[-1]
            base = desired
            desired = servo.correct(base,last[0])
            if right is not None:
                # Same previous packet and immutable nominal. Only a package
                # with trained pad feedback may also command joints 41/43.
                fine = right.correct(base,last[0])
                desired[31:38] = fine[31:38]
                desired[digits] = fine[digits]
            if not np.isfinite(desired).all() or (desired<lo-1e-7).any() or (desired>hi+1e-7).any():
                raise ValueError('Corrected motor target outside bounds')
            step = desired-last[6]
            if abs(step).max()>.004:
                raise ValueError('Corrected motor slew')
            speed = step/cell.dt
        return original(desired,speed)

    cell.command = adjusted
    return nominal
