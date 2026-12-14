"""Pre-commit an immutable, disjoint, unfiltered sequence of station draws per candidate."""
import argparse
import hashlib
import json
from pathlib import Path

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save


PROTOCOL = dict(version='held-stability-1', plant='Station.draw / HeldCell support_n=0',
                evaluator='check_tamp_fix.assess with holder_mode + mesh screening',
                horizon_ms=70000, series=2, count=20, minimum_per_series=18,
                training_seed_ceiling=1000000000, first_evaluation_seed=1300000000,
                max_loaded_gap_mm=.25, max_loaded_overlap_mm=.5,
                no_retries=True, domain_filter=False, scripts=False,
                selection='freeze actors and all inputs before evaluation; no test-time updates',
                intervention='separate paired interventions, never part of ordinary scores')


def cases(fingerprint):
    # The evaluation region is not used for development. No rejection based on
    # IK feasibility, scene geometry, teacher success or student performance.
    raw = hashlib.shake_256(('coforobo-stable-v1:'+fingerprint).encode()).digest(320)
    seq = [PROTOCOL['first_evaluation_seed']+int.from_bytes(raw[i:i+8], 'big')%800000000
           for i in range(0,320,8)]
    if len(set(seq)) != 40:
        raise ValueError('Seed collision; register a new protocol before any evaluation')
    return [seq[:20], seq[20:]]


def register(folder, files):
    files = sorted(Path(f) for f in files)
    if not files:
        raise ValueError('No frozen inputs')
    hashes = {str(f): digest(f) for f in files}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    folder.mkdir(exist_ok=False, parents=True)
    save(folder/'registration.json', dict(protocol=PROTOCOL, files=hashes, fingerprint=fingerprint,
                                          cases=cases(fingerprint)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('files', nargs='*', type=Path)
    args = p.parse_args()
    if args.files:
        register(args.folder, args.files)
    else:
        args.folder.mkdir(exist_ok=False, parents=True)
        save(args.folder/'protocol.json', PROTOCOL)
