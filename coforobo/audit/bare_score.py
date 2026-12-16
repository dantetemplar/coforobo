"""Out-of-band diagnostics for the inclined reset. Not an acceptance receipt."""


from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareCell
from coforobo.env.bed import FLOOR, ZONE
from coforobo.env.press_cell import DOSE, LIP, R
from coforobo.types import JsonObject


def supported(base: np.ndarray,handle: np.ndarray,grip: np.ndarray) -> np.ndarray:
    return (base>.5)&(handle==0.)&(grip.min(axis=1)>.5)


def evaluate(cell: BareCell, failure: str | None) -> JsonObject:
    from coforobo.env.bare import VERSION
    n = len(cell.trace['ctrl'])
    report: JsonObject = dict(tool=VERSION,samples=n,eligible=False,physical=False)
    if cell.hybrid_coffee:
        report['coffee_kg'] = cell.powder.mass_budget()
    failure = failure or cell.coffee_fault
    if failure or not cell.return_tick or not cell.powder.bound:
        return dict(report,failure=failure or 'Incomplete')
    w = {k:np.asarray(v) for k,v in cell.trace.items()}
    # Last two free joints are identical with and without the floating base.
    q = w['qpos'][:, -14:]
    anchor = cell.return_tick
    basket = Rotation.from_quat(q[:,[4,5,6,3]])
    tool = Rotation.from_quat(q[:,[11,12,13,10]])
    z = q[:,2]-q[0,2]
    grip = w['grip_n'].min(1)>.5
    mat = w['mat_n']
    fork = w['fork_n']
    pad = w['pad_n']
    travel = w['travel']
    level = basket.as_matrix()[:,2,2]>=np.cos(np.radians(3.))
    lift = np.flatnonzero(grip & level & (mat<.1) & (fork<.25) & (z>.110))
    seat = np.flatnonzero(fork>.25)
    loaded = np.flatnonzero(w['dose']>0.)
    force = w['tool_forces'][:,2,2]
    active = np.flatnonzero(force>.5)
    air = q[:,9]-q[0,9]
    carry = np.flatnonzero(air>.090)
    if not all(len(x) for x in (lift,seat,loaded,active,carry)):
        return dict(report,failure='Missing physical event')
    errors = []

    def require(ok: bool | np.bool_,message: str) -> None:
        if not ok:
            errors.append(message)

    first = np.flatnonzero(z>.003)[0]
    dose = loaded[0]
    end = dose+3500
    peak = int(np.argmax(force))
    start,stop = active[0],active[-1]
    turn = carry[0]+100
    if not first<=lift[0]<seat[0]<dose<end<=anchor-1500<anchor<turn<start<peak<stop<n-1:
        return dict(report,failure='Incorrect physical order')
    require(not grip[0] and grip[first:].all(),'Left grip interrupted')
    require((mat[lift[0]:anchor]<.1).all() and (z[lift[0]:anchor]>=.095).all(),'Lost lift')
    require(not w['handle_mat_n'][lift[0]:].any(),'Handle used as a prop')
    chute = np.array([.416,.265,1.190])
    chute[:2] += cell.domain.pose[3:]
    seated = grip & level & (fork>.25) & (np.linalg.norm(q[:,0:3]-chute,axis=1)<.006)
    pressed = seated & (pad>.2) & (travel>=.004)
    require(dose>=79 and pressed[dose-79:dose+1].all() and pad.max()<=6. and travel.max()<=.008
            and not ((pad>.2)&~seated).any(),'Invalid button press')
    require(np.allclose(w['dose'],np.clip((np.arange(n)-dose+1)/3500,0.,1.),atol=1.e-6,rtol=0.)
            and seated[dose:end].all() and level[dose:].all(),'Interrupted dose or tilted holder')
    returned = slice(anchor-1500,anchor)
    require(w['steady'][returned].all() and (fork[returned]<.25).all() and (pad[returned]<.2).all()
            and (travel[returned]<.0005).all() and z[anchor-1]>=.11
            and np.ptp(q[returned,0:3],axis=0).max()<=.006,'Unstable loaded return')
    support = supported(w['base_n'],w['handle_mat_n'],w['grip_n'])
    require(support[turn-499:turn+1].all() and support[active].all() and support[-500:].all(),
            'Lost bottom support or grip')
    yaw = 45.+basket.as_euler('ZYX',degrees=True)[:,0]
    require(-15.<yaw[turn]<-5. and ((yaw[active]>-15.)&(yaw[active]<-5.)).all(),'Missing turn')
    require(cell.fields[turn//100].std()<cell.fields[anchor//100].std(),'No distribution')
    palm = -w['tool_forces'][:,0,2]
    lateral = np.linalg.norm(w['tool_forces'][:,2,:2],axis=1)
    strong = force>.85*force[peak]
    share = palm[strong].sum()/force[strong].sum()
    require(len(active)>250 and np.diff(active).max()<=20 and (w['patch_n'][strong].sum(0)>0.).all(),
            'Interrupted or incomplete coverage')
    require(share>.5 and 50.<force[peak]<115. and lateral[strong].max()<.25*force[peak],
            'Invalid palm load')
    rel = basket.inv().apply(q[:,7:10]-q[:,0:3])
    offset = np.linalg.norm(rel[active,:2],axis=1)
    relative = basket.inv()*tool
    if not isinstance(relative, Rotation):
        raise TypeError("Invalid tool rotation")
    require(offset.max()<R-.029 and relative.as_matrix()[active,2,2].min()>np.cos(np.radians(2.))
            and np.ptp(rel[peak-119:peak+1,2])<.00025,'Misaligned or unsettled press')
    grasp = w['right_n'].sum(1)+w['palm_n']
    park = w['park_n']
    require((park[active]<.1).all() and air[stop:].max()>.06 and
            (grasp[(air>.003)&(force<.1)&(park<.1)]>=.5).all() and
            (grasp[turn-99:turn+1]>.5).all() and (park[turn-99:turn+1]<.1).all() and
            (air[turn-99:turn+1]>.090).all(),'Unsupported tamper')
    require((park[-500:]>.5).all() and (grasp[-500:]<.1).all() and
            np.linalg.norm(q[-1,7:9]-q[0,7:9])<.010 and tool.as_matrix()[-1,2,2]>.999,'Not parked')
    bed = cell.powder
    surface = bed.surface()
    raw_density = getattr(bed, "density", None)
    density = np.asarray(raw_density) if raw_density is not None else np.full(7, 300.)
    local = density[ZONE] if density.size==7 else density
    mass = ((surface-FLOOR)*local).mean()*np.pi*R**2
    require(surface.max()<LIP and surface.min()>FLOOR and np.ptp(surface)<.001 and bed.lost<=.02
            and abs(mass-DOSE*(1-bed.lost))<1.e-10,'Uneven puck or material loss')
    report.update(physical=not errors,failure='; '.join(errors) or None,peak_N=float(force[peak]),
                  palm_share=float(share),base_min_N=float(w['base_n'][active].min()),
                  max_offset_mm=float(1000*offset.max()),grip_gaps_ms=int((~grip[first:]).sum()))
    return report
