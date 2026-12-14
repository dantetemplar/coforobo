"""Visualize the first push of the independently scored early-relief study."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.night.dual_load import EARLY_DIR, verdict
from coforobo.render.stream_video import render
from coforobo.render.video_layout import CORAL, TEAL


def history(directory, mode):
    path = directory / ('00_push_'+mode+'.npz')
    row = json.loads(path.with_suffix('.json').read_text())
    if row['score'] != verdict(row, path) or not row['score']['native']:
        raise ValueError('Expected paired complete measurements')
    with np.load(path, allow_pickle=False) as data:
        forces = data['measured'][:, 0]
        net = np.linalg.norm(forces.reshape(-1, 20, 3).mean(axis=1), axis=1)
        return row, net


def panel(directory):
    base, control = history(directory, 'observer')
    variant, early = history(directory, 'early')
    if (base['scene'], base['push']) != (variant['scene'], variant['push']):
        raise ValueError('Different starting conditions')
    if not variant['score']['dual']:
        raise ValueError('The selected trial failed one of its load checks')

    return [('Control (1 mm)', control, CORAL), ('Early (1.4 mm)', early, TEAL)]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=EARLY_DIR)
    p.add_argument('--output', type=Path, default=Path('out/early_repeat.mp4'))
    p.add_argument('--preview', action='store_true')
    args = p.parse_args()
    render(args.directory / 'first_push_episode.npz', args.output, args.preview,
           loads=panel(args.directory), poster=4)
