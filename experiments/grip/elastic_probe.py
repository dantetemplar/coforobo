"""Finite-difference response of the two motor heads, not a physical trial."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.grip.elastic_labels import matrices
from experiments.grip.fine_features import fine
from experiments.common.finish_examples import calibration
from experiments.grip.train_compress import examples


def probe(root,dest):
    torch.set_num_threads(1)
    stroke = calibration(root)[1]
    records = []
    for i in range(4):
        x,_,_ = examples(root/f'dstroke{i}',stroke,rollins=True,encoder=fine)
        # Primary teacher samples (5 ms spacing), not aligned augmentations.
        records.append(x[:1500:5])
    batch = np.vstack(records)
    transforms = matrices(batch).numpy().reshape(len(batch),3,7,4)
    # Synthetic differential input for the *network*; expected response is
    # opposite the change in relative hand position or angle. No order cues.
    responses = {}
    with torch.no_grad():
        for name in ('fine3','elastic1'):
            policy = Hand(root/name/'hand.pt').model.eval()
            output = []
            for k,amount in enumerate((.5,.5,2.,2.)):
                diff = transforms[:,1,:,k]*amount
                pos,neg = batch.copy(),batch.copy()
                for j in (29,158):
                    pos[:,j:j+7] += diff*.001
                    neg[:,j:j+7] -= diff*.001
                def action(x):
                    return policy(torch.tensor(x,dtype=torch.float32))[1][:,:7].numpy()
                response = (action(neg)-action(pos))*.5
                correct = transforms[:,2,:,k]*amount
                ratio = np.sum(response*correct,axis=1)/np.maximum(1e-10,np.sum(correct**2,axis=1))
                output.append(dict(component=k,gain=np.percentile(ratio,[5,50,95]).tolist(),
                                   wrong_sign=int((ratio<0).sum())))
            print(name,len(batch),[round(o['gain'][1],4) for o in output],flush=True)
            responses[name] = output
    save(dest,dict(physical=False,split='training diagnostic',samples=len(batch),results=responses))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    probe(**vars(p.parse_args()))
