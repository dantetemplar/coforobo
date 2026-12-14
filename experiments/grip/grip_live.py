"""Optional full-cycle transfer. The wrist residual runs from the very first packet."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.grip.grip_env import JOINTS, PERIOD, command_block, observation
from experiments.grip.grip_ppo import GripNet, digest


class GripResidual:
    """No world state or episode phase; the buffer cursor only interpolates a 100 ms action."""
    def __init__(self, path, gain=1.):
        if not 0. < gain <= 1.:
            raise ValueError('Expected a positive residual gain up to one')
        self.gain = gain
        path = Path(path)
        state = torch.load(path, weights_only=True, map_location='cpu')
        self.net = GripNet().eval()
        self.net.load_state_dict(state['model'])
        self.info = dict(checkpoint=str(path.resolve()), sha256=digest(path), update=state['iteration'])
        if gain != 1.:
            self.info['gain'] = gain
        self.last = np.zeros(10)
        self.remaining = iter(())
        self.actions = []
        self.corrections = []

    @torch.no_grad()
    def apply(self, packet, command, order, bounds):
        adjustment = next(self.remaining, None)
        if adjustment is None:
            idx = order[JOINTS]
            nominal = np.clip(command[JOINTS], *bounds[JOINTS].T)
            obs = observation(nominal, packet.q[idx], packet.dq[idx], packet.tau[idx], packet.touch[0], self.last)
            action = self.net.actor(torch.from_numpy(obs)).numpy()
            if not np.isfinite(action).all():
                raise ValueError('Nonfinite hand correction')
            trajectory, self.last = command_block(np.zeros((PERIOD, 10)), self.last, action)
            self.remaining = iter(self.gain*trajectory)
            adjustment = next(self.remaining)
            self.actions.append(action)
        updated = command.copy()
        updated[JOINTS] = np.clip(command[JOINTS], *bounds[JOINTS].T)+adjustment
        self.corrections.append(adjustment)
        return updated

    def diagnostics(self):
        return dict(grip_actions=np.asarray(self.actions), grip_delta=np.asarray(self.corrections))


def main():
    from experiments.transformer.attn_actor import TransformerActor
    from experiments.common.feedback_trial import trial
    from experiments.transformer.run_attn import DEFAULT
    from experiments.transformer.run_student import challenge, stress
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, help='Omit for an unmodified Transformer control')
    p.add_argument('--gain', type=float, default=1., help='Fixed deployment attenuation, not a phase gate')
    p.add_argument('--motor-gain', type=float, default=1., help='Transformer projection sharpness')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--xy', action='store_true', help='Use the established combined stress scene instead of a normal demo')
    args = p.parse_args()
    torch.set_num_threads(1)
    model = TransformerActor(DEFAULT, motor_gain=args.motor_gain)
    hand = GripResidual(args.checkpoint, args.gain) if args.checkpoint else None
    fixture = challenge(args.seed, 0) if args.xy else None
    fault = stress(args.seed, 0, False, True)[1] if args.xy else None
    args.output.parent.mkdir(exist_ok=True, parents=True)
    job = (args.output.parent, 0, 'push' if args.xy else 'reset', True, args.output.name)
    trial(job, seed=args.seed, student=model, fixture=fixture, fault=fault, grip_policy=hand)
    row = json.loads((args.output/'result.json').read_text())
    print(row, flush=True)
    if not row['task_success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
