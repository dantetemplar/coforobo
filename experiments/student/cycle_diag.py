"""Train-scene diagnostics of the right-hand approach. Not an evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import modal

from experiments.student.cloud import groups
from experiments.student.selfplay_cloud import app as base_app
from experiments.student.selfplay_cloud import heldout
from experiments.student.split import representatives

app=modal.App('coforobo-cycle-diag')
app.include(base_app)


@app.local_entrypoint()
def main(model: str,count: int=12,folder: str='train_diag'):
    names=list(representatives(groups()['train']))[:count]
    dest=Path('out/student05')/model[:12]/folder
    dest.mkdir(exist_ok=True,parents=True)
    jobs=[(n,model,False,61000) for n in names if not (dest/(n+'.json')).exists()]
    for row in heldout.starmap(jobs,order_outputs=False):
        (dest/(row['name']+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False))
        print(row['name'],row['failure'],row.get('rel_near_mm'),row.get('rel_end_mm'),flush=True)
