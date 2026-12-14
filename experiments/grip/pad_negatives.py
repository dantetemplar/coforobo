"""Training-only stale sensor negatives. No epoch or lag input to the policy."""
import numpy as np

from experiments.grip.pad_feedback import WIDTH

# Measured channels within both bands, never the current action proposal.
SLICES = ((12,19),(19,26),(26,30),(12,30))


def stale(filtered,indices,lag,span):
    if lag<0 or span not in SLICES or filtered.shape[1]!=2*WIDTH:
        raise ValueError('Invalid band layout or lag')
    # The constant initial value extension commutes with each causal EMA.
    delayed = np.maximum(0,indices-lag)
    values = filtered[indices].copy()
    for i in (0,WIDTH):
        part = slice(i+span[0],i+span[1])
        values[:,part] = filtered[delayed,part]
    return values


def augment(x,stop):
    # Cover all earlier motions, with denser negatives around physical
    # pickup. The release portion is deliberately not labelled as quiet.
    ids = np.r_[0:stop:32,39500:42500:8]
    return np.vstack([stale(x,ids,lag,span) for lag in (30,85,155,220) for span in SLICES])
