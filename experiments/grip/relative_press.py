"""Express measured configurations relative to this tick's own nominal goals.

The 22 nominal channels remain unchanged. Two causal telemetry bands use the
same coordinate transform, respecting the SDK finger order. No object state.
"""
from experiments.grip.fine_features import FinePress


def relative(x):
    if x.shape[-1]!=280:
        raise ValueError('Require two full tactile bands')
    out = x.clone() if hasattr(x,'clone') else x.copy()
    for i in (22,151):
        out[...,i:i+14] -= x[...,1:15]
        # Incoming sensor order is thumb/index/middle, whereas actuator
        # commands are thumb/middle/index. The left fingers have no nominal
        # channels in this readout, so their angles stay absolute.
        out[...,i+21:i+28] -= x[...,[15,16,17,20,21,18,19]]
    return out


class RelativePress(FinePress):
    def forward(self,x):
        return super().forward(relative(x))
