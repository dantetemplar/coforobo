"""Held-press IL admission and compact export, outside the immutable episode archive."""
import argparse
import json
from pathlib import Path

from experiments.common.audit_cell import digest
from experiments.common.cell_data import write_cache
from experiments.common.cell_teacher import save
from experiments.tamping.check_tamp_fix import replay
from experiments.common.held_press import VERSION
from experiments.common.press_cell import Station


def export(folder, dest):
    info = json.loads((folder/'initial.json').read_text())
    result = json.loads((folder/'result.json').read_text())
    if info.get('holder_mode') != VERSION or not result['success'] or result['hold']['gaps_ms']:
        raise ValueError('Not a successful continuously held press')
    if 'operator' in info:
        from mcp_flow.spatial import verify
        operator = verify(folder, info)
    else:
        operator = dict(source='held-ik')
    domain = Station.from_record(info['domain'])
    dest.mkdir(exist_ok=False, parents=True)
    checks = replay(folder, verify_packets=True)
    if not checks['success'] or checks['steps'] != result['samples']:
        raise ValueError('Replay refused')
    checks.update(operator=operator, inputs={k: digest(folder/k) for k in
                  ('world.npz', 'telemetry.npz', 'initial.json', 'result.json')})
    save(dest/'audit.json', checks)
    print('Replay', domain.seed, max(checks['max_errors'].values()), flush=True)
    cache = write_cache(folder, dest/'il', domain, operator['source'], digest(dest/'audit.json'))
    print('Cache', cache['seed'], cache['decisions'], cache['sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    args = p.parse_args()
    export(args.folder, args.dest)
