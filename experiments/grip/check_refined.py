"""Exercise the full fast path on recorded inputs, never a new cycle claim.

Compare the servo's emitted targets to separately loaded controllers, restart
all filters during input, pressure and release, and check untouched channels
against the exact old trace. No integration with replayed future observations.
"""
import argparse
import io
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.feedback.audit_hands import combine
from experiments.common.carry_data import hand_state,restore_hand
from experiments.common.cell_teacher import save
from experiments.common.compress_net import load_hand
from experiments.grip.loaded_servo import install
from experiments.grip.pad_feedback import AXES
from experiments.common.policy import OUT
from experiments.common.proprio import Packet
from experiments.grip.refined_hand import RefinedHand
from experiments.common.stable_review import load
from experiments.common.support_net import Support

RESTART = (40954,48099,56745)


def intervals(delta):
    peak = np.max(abs(delta),axis=1)*1000
    ids = np.flatnonzero(peak>1.e-6)
    return dict(peak_mrad=float(peak.max()),nonzero=len(ids),
                first_ms=int(ids[0]) if len(ids) else None,last_ms=int(ids[-1]) if len(ids) else None)


def recover(path,controller):
    buf = io.BytesIO()
    np.savez(buf,**hand_state(controller))
    buf.seek(0)
    clone = load_hand(path)
    with np.load(buf) as data:
        restore_hand(clone,data)
    if controller.samples!=clone.samples:
        raise ValueError('Different interpolation state')
    return clone


def inspect(folder,wrist,path):
    meta = load(folder/'initial.json')
    state = torch.load(path,weights_only=True,map_location='cpu')
    if (meta['scope']!='full-development' or meta['domain']['seed']>=10**9 or 'intervention' in meta
            or digest(wrist)!=meta['wrist'] or state['pressure']['sha256']!=meta['hand']):
        raise ValueError('Expected the same base networks on an ordinary full trace')
    with np.load(folder/'world.npz') as data,np.load(folder/'packets.npz') as packets:
        base,prior = data['nominal'],data['desired']
        x = {k:packets[k] for k in Packet.__annotations__}
    if len(base)<60000 or len(prior)!=len(base) or any(len(v)!=len(base) for v in x.values()):
        raise ValueError('Truncated reference')
    model = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    history = []
    cell = SimpleNamespace(model=model,controller=SimpleNamespace(history=history),dt=.001,
                           command=lambda target,speed:target)
    nominal = install(cell,wrist,hand=path)
    left = Support(wrist)
    hand = load_hand(path)
    if not isinstance(hand,RefinedHand):
        raise ValueError('Wrong hand layout')
    commands = np.empty_like(base)
    output = np.empty_like(base)
    output[0] = base[0]
    commands[0] = cell.command(base[0],np.zeros(45))
    for i,goal in enumerate(base[1:],1):
        if i in RESTART:
            hand = recover(path,hand)
        last = Packet(**{k:v[i-1] for k,v in x.items()})
        history[:] = [(last,None,None,None,None,None,commands[i-1])]
        commands[i] = cell.command(goal,np.zeros(45))
        output[i] = combine(goal,last,left,hand)
    np.testing.assert_array_equal(nominal,base)
    np.testing.assert_array_equal(commands,output)
    np.testing.assert_array_equal(commands[:,:31],prior[:,:31])
    fixed = np.setdiff1d(np.arange(45),np.r_[17:24,31:38,39,41,42,43])
    np.testing.assert_array_equal(commands[:,fixed],base[:,fixed])
    # With no palm term the right arm/pressure network should be unchanged
    # on exactly the same observations. Only two new finger channels remain.
    if hand.palm is None:
        a = np.setdiff1d(np.arange(45),AXES)
        np.testing.assert_array_equal(commands[:,a],prior[:,a])
    if not np.isfinite(commands).all() or abs(np.diff(commands,axis=0)).max()>.004:
        raise ValueError('Invalid drive')
    delta = commands-prior
    row = dict(scope='fixed input parity only, not a physical trial',source=folder.name,
               packets=digest(folder/'packets.npz'),world=digest(folder/'world.npz'),
               hand=digest(path),wrist=digest(wrist),exact=len(commands),restart=list(RESTART),
               arm=intervals(delta[:,31:38]),digits=intervals(delta[:,AXES]),
               max_slew=float(abs(np.diff(commands,axis=0)).max()))
    print(row,flush=True)
    return row


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','path','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    result = inspect(args.folder,args.wrist,args.path)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different controller audit')
    else:
        save(args.dest,result)
