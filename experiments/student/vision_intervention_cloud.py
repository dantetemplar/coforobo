"""One CPU-only cached-feature diagnostic."""
import hashlib
import json
from pathlib import Path

import modal

from experiments.student.drive_cloud import DEST, MANIFEST, OUT, gpu, groups, model_path, mounts

app = modal.App('coforobo-vision-intervention')


@app.function(image=gpu,cpu=2,memory=6144,volumes=mounts,timeout=240,retries=0)
def probe(sha, manifest):
    from experiments.student.vision_intervention import run
    return run(DEST,manifest,groups(),model_path(sha))


@app.function(image=gpu,cpu=2,memory=6144,volumes=mounts,timeout=140,retries=0)
def matched_probe(sha,subset):
    import torch

    from experiments.student.drive_fit import group_data, load_model
    from experiments.student.scene_fit import starts
    from experiments.student.vision_intervention import intervene
    torch.set_num_threads(2)
    model = load_model(model_path(sha),'cpu')
    data = group_data(DEST,subset,'cpu')
    length = min(row['decisions'] for row in subset.values())-3
    with torch.inference_mode():
        rows = intervene(model,data,starts(data),length)
    return dict(names=sorted(subset),common_length=length,interventions_mrad=rows)


@app.local_entrypoint()
def main(matched: bool=False):
    if matched:
        from experiments.student.scene_cloud import matched as manifest
        sha = hashlib.sha256((OUT/'matched.pt').read_bytes()).hexdigest()
        result = matched_probe.remote(sha,manifest()['val'])
    else:
        sha = hashlib.sha256((OUT/'bc.pt').read_bytes()).hexdigest()
        result = probe.remote(sha,json.loads(MANIFEST.read_text()))
    result.update(checkpoint=sha,manifest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    name = 'matched_intervention.json' if matched else 'vision_intervention.json'
    with Path(OUT/name).open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(result)
