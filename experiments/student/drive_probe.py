"""Read-only substitution diagnostics on train roll-ins. No student updates."""
from __future__ import annotations

import json

import modal

from experiments.student.aligned_cloud import DEST
from experiments.student.cloud import gpu
from experiments.student.drive_cloud import MANIFEST, OUT, model_path
from experiments.student.drive_report import collection
from experiments.student.ppo_cloud import mounts, replay_setup

app=modal.App('coforobo-drive-diagnosis')


@app.function(image=gpu,cpu=2,memory=5120,volumes=mounts,max_containers=6,timeout=160,retries=0)
def probe(name,receipt,sha):
    import torch

    replay_setup()
    from experiments.student.drive_fit import knots, load_item, load_model
    from experiments.student.fit import history_indices
    torch.set_num_threads(1)
    net=load_model(model_path(sha),'cpu')
    record=torch.load(DEST/'rollins'/sha/(name+'.pt'),map_location='cpu',weights_only=True)
    cache=load_item(DEST,receipt)
    n=len(record['ticks'])
    if cache['ticks'][:n].tolist()!=record['ticks']:
        raise ValueError('Different delivery times')
    idx=history_indices(torch.zeros(n,dtype=torch.long))
    y=knots(cache)['target'][:n,4,:45]
    estimates={}
    with torch.inference_mode():
        for v,cam in [('clean',cache),('live',record)]:
            for k,body in [('clean',cache),('live',record)]:
                estimates[v+'_'+k]=net(cam['vision'][idx],body['sensors'][idx])[:,4,:45]
    rows=[]
    for i,t in enumerate(record['ticks']):
        dx=record['sensors'][i]-cache['sensors'][i]
        err=dx[-45:]
        actual=estimates['live_live'][i]
        row=dict(tick=t,joint=int(err.abs().argmax()),max_mrad=float(err.abs().max()*1000),
                 left_mrad=float(err[17:24].abs().max()*1000),first_sensor_drift=float((dx[:-45]/net.std[:-45]).abs().mean()),
                 vision_cosine=float(torch.cosine_similarity(record['vision'][i].flatten().float(),cache['vision'][i].flatten().float(),0)),
                 arm_errors={key:float((v[i,17:24]-y[i,17:24]).abs().mean()*1000) for key,v in estimates.items()})
        if i in (0,1,2,3,5,8,10,15,20):
            row.update(delta=actual[17:24].tolist(),target=y[i,17:24].tolist(),left_error=err[17:24].tolist())
        rows.append(row)
    return dict(name=name,rows=rows)


@app.local_entrypoint()
def main():
    manifest=json.loads(MANIFEST.read_text())
    sha=json.loads((OUT/'bc.json').read_text())['sha256']
    dest=OUT/'diagnosis'
    dest.mkdir(exist_ok=True)
    for row in probe.starmap([(n,manifest['train'][n],sha) for n in collection(manifest)],order_outputs=False):
        (dest/(row['name']+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False))
        print(row['name'],row['rows'][0]['max_mrad'],row['rows'][10]['max_mrad'],flush=True)
