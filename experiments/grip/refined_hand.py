"""Frozen sensor-only hand composition; all enabled networks run continuously.

Each package has one pressure network. The optional palm correction modifies
its requested arm angles, and digit feedback acts on two separate joints.
No observation selects networks, a trajectory, or an execution phase.
"""
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.grip.history_motor import HistoryMotor
from experiments.grip.pad_feedback import PadFeedback,AXES
from experiments.grip.palm_feedback import PalmFeedback


def checked(ref):
    p = Path(ref['file'])
    if digest(p)!=ref['sha256']:
        raise ValueError('Refinement weights have changed')
    return p


class RefinedHand:
    def __init__(self,state):
        if state['layout']!='continuous-refinement-1' or set(state)!={'layout','pressure','digits','palm'}:
            raise ValueError('Unknown composition')
        press = torch.load(checked(state['pressure']),weights_only=True,map_location='cpu')
        if not press.get('history_motor'):
            raise ValueError('Expected history feedback')
        self.pressure = HistoryMotor(press)
        self.digits = PadFeedback(checked(state['digits']))
        self.palm = None if state['palm'] is None else PalmFeedback(checked(state['palm']))

    @property
    def samples(self):
        return self.pressure.samples

    @samples.setter
    def samples(self,n):
        self.pressure.samples = n

    def correct(self,nominal,packet):
        base = nominal.copy()
        if self.palm is not None:
            base[31:38] += self.palm.step(nominal,packet)
        out = self.pressure.correct(base,packet)
        command = nominal.copy()
        command[31:38] = out[31:38]
        command[[39,42]] = out[[39,42]]
        command[AXES] += self.digits.step(nominal,packet)
        # Do not silently enlarge the permitted range by adding networks.
        if not np.isfinite(command).all() or abs(command-nominal).max()>.040000001:
            raise ValueError('Combined hand adjustment outside bounds')
        return command

    def filters(self):
        out = dict(digit_ema=self.digits.filtered,digit_delta=self.digits.offset)
        if self.palm is not None:
            out.update(palm_ema=self.palm.filtered,palm_delta=self.palm.offset)
        if any(v is None for v in out.values()):
            raise ValueError('Cannot snapshot uninitialized feedback')
        return out

    def restore(self,arrays):
        if ('palm_ema' in arrays)!=(self.palm is not None):
            raise ValueError('Different palm configuration')
        for name,net in [('digit',self.digits),('palm',self.palm)]:
            if net is not None:
                x,y = arrays[name+'_ema'],arrays[name+'_delta']
                if (x.shape!=(2,net.net.mean.numel()//2) or y.shape!=net.offset.shape
                        or not np.isfinite(x).all() or not np.isfinite(y).all()):
                    raise ValueError('Corrupt feedback snapshot')
                net.filtered,net.offset = x.copy(),y.copy()
