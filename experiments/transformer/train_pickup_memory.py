"""Train a soft visual write policy instead of the two-vote/encoder lock rules."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.policies.stream_net import StreamNet
from coforobo.policies.train_stream import load, NIGHT
from experiments.common.policy import OUT
from experiments.transformer.student_data import FOLDER, TRAIN, VALID
from experiments.transformer.student_net import GripMemory


@torch.no_grad()
def examples(net, seeds, sources):
    x, q, y, _ = load(seeds)
    initial = y[:, 0]+.055*torch.randn_like(y[:, 0])
    candidate, logits, _ = net(x, q, initial)
    # Sample later postures with independent, unreliable visual proposals.
    # Train against motor imitation error, without a lock label or desired gate.
    tails = []
    for name in sources:
        with np.load(OUT/name/'world.npz') as w:
            tails.append(w['qpos'][4000:28000:100, 7:52])
    extra = torch.tensor(np.stack(tails)).float()[torch.randint(len(tails), (len(q),))]
    extra = extra[torch.arange(len(q))[:, None], torch.randint(extra.size(1), (len(q), 36))]
    late = torch.randn(len(q), extra.size(1), 4)
    return (initial, torch.cat([q, extra], 1), torch.cat([logits, torch.randn_like(late[:, :, 0])*12.], 1),
            torch.cat([candidate, late], 1), torch.cat([y, y[:, -1:].expand_as(late)], 1))


def predict(model, initial, q, logits, proposal):
    gain = model(q, logits)
    state = initial
    outputs = []
    for weight, action in zip(gain.unbind(1), proposal.unbind(1), strict=True):
        state = state + weight*(action-state)
        outputs.append(state)
    return torch.stack(outputs, 1), gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=FOLDER)
    args = parser.parse_args()
    torch.manual_seed(6615)
    torch.set_num_threads(3)
    net = StreamNet().eval()
    net.load_state_dict(torch.load(NIGHT/'stream_v1.pt', weights_only=True, map_location='cpu')['net'])
    train = examples(net, range(3301, 3310), TRAIN)
    valid = examples(net, [3310], VALID)
    model = GripMemory()
    opt = torch.optim.AdamW(model.parameters(), lr=.006)
    for epoch in range(120):
        for ids in torch.randperm(len(train[0])).split(256):
            initial, q, logits, proposal, target = [a[ids] for a in train]
            pred, _ = predict(model, initial, q+.003*torch.randn_like(q), logits, proposal)
            loss = F.smooth_l1_loss(pred, target, beta=.06)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch+1) % 30 == 0:
            with torch.no_grad():
                pred, gain = predict(model, *valid[:-1])
                err = (pred-valid[-1]).abs()
                report = dict(train=len(train[0]), validation=len(valid[0]),
                              mae=float(err.mean()), final_mae=float(err[:, -1].mean()),
                              baseline_final_mae=float((valid[0]-valid[-1][:, -1]).abs().mean()),
                              late_write_max=float(gain[:, 28:].max()))
                print(epoch+1, report, flush=True)
    with (args.root/'pickup.pt').open('xb') as f:
        torch.save(dict(model=model.state_dict(), head='pickup', seed=6615), f)
    with (args.root/'pickup.json').open('x') as f:
        json.dump(report, f, indent=2)


if __name__ == '__main__':
    main()
