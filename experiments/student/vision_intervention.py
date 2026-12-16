"""Offline, paired interventions on drive03. No test scenes or policy roll-ins."""
from __future__ import annotations


def ridge_probe(train, val, y, target):
    """Train-only centering & fixed ridge. Report validation joint error in mrad."""
    import torch
    x = train.double().flatten(1)
    center = x.mean(0)
    x = x - center
    test = val.double().flatten(1) - center
    kernel = x @ x.T
    ridge = kernel.diag().mean().clamp_min(1.e-12) * .1
    beta = torch.linalg.solve(kernel + ridge * torch.eye(len(x)), (y-y.mean(0)).double())
    pred = y.mean(0) + test @ x.T @ beta
    return float((pred-target).square().mean().sqrt()*1000)


def intervene(model, data, starts, length):
    import torch

    from coforobo.policy.visual_student import JOINTS
    ix = starts[:, None] + torch.arange(length)
    h = data['history'][ix]
    if len(starts)<2 or not torch.equal(h[:,:,0].maximum(starts[:,None]),h[:,:,0]):
        raise ValueError('Need distinct, complete episode histories')
    v = data['vision']
    tokens = torch.cat([model.tokens(v[i:i+256],data['sensors'][i:i+256]) for i in range(0,len(v),256)])
    donor = h.roll(1,0)
    def decode(vi, motor):
        x = torch.cat([tokens[vi,:48],tokens[motor,48:]],-1).flatten(0,1)
        pred = torch.cat([model.predict(chunk)[:,4,JOINTS] for chunk in x.split(256)])
        return pred.reshape(*ix.shape,-1)
    y = data['target'][ix][:,:,4,JOINTS]
    if not data['valid'][ix][:,:,4].all():
        raise ValueError('Invalid target in common prefix')
    base = decode(h,h)
    out = {}
    for key,p in [('scene_image',decode(donor,h)),('scene_motor',decode(h,donor)),
                  ('other_time_image',decode(h.roll(length//2,1),h)),
                  ('other_time_motor',decode(h,h.roll(length//2,1)))]:
        out[key] = {}
        for part,select in [('first',slice(1)),('approach',slice(1,60)),('common',slice(None))]:
            def mae(x,sel=select):
                return float(x[:,sel].abs().mean()*1000)
            out[key][part] = dict(base=mae(base-y),intervened=mae(p-y),change=mae(p-base),
                                  between_scene_target=mae(y-y.roll(1,0)))
    return out


def run(root, manifest, parts, checkpoint):
    import torch

    from experiments.student.drive_fit import group_data, load_item, load_model
    from experiments.student.split import representatives
    torch.set_num_threads(2)
    model = load_model(checkpoint,'cpu')
    names = {p:list(representatives(parts[p])) for p in ('train','val')}
    def first(part):
        rows = []
        for name in names[part]:
            item = load_item(root,manifest[part][name])
            # Fixed 6 s left-arm target; this is a label, NOT a model input.
            q = item['desired'][item['ticks'][0]+5999,17:24]
            rows.append((item['vision'][0].float().clone(),item['sensors'][0].clone(),q.clone()))
        v,s,y = (torch.stack(col) for col in zip(*rows,strict=True))
        z = model.tokens(v,s)
        return dict(rgb=v[:,:,:384],depth=v[:,:,384:768],xyz=v[:,:,768:],
                    fused=z[:,:48],motor=z[:,48:],sensors=s),y
    with torch.inference_mode():
        train,y = first('train')
        val,target = first('val')
        probes = {k:ridge_probe(train[k],val[k],y,target) for k in train}
        probes['train_mean'] = float((target-y.mean(0)).square().mean().sqrt()*1000)
        subset = {n:manifest['val'][n] for n in names['val']}
        d = group_data(root,subset,'cpu')
        starts = torch.where(d['history'][:,0]==d['history'][:,-1])[0]
        if len(starts)!=len(subset):
            raise ValueError('Missing episode starts')
        n = min(r['decisions'] for r in subset.values())-1
        return dict(names=names,common_length=n,initial_to_6s_rmse_mrad=probes,
                    interventions_mrad=intervene(model,d,starts,n))
