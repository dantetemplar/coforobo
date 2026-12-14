"""Offline tamp mechanics review of the frozen Cell 3.2 demonstrations. No training or retries."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from coforobo.render.video_layout import font
from experiments.common.audit_cell import digest, restore_domain
from experiments.common.bed import FLOOR, POINTS, ZONE
from experiments.common.cell import Cell
from experiments.common.powder import LIP


def load_path(info, w, peak):
    """Re-evaluate contacts at the peak using exactly the archived pre-step state."""
    cfg = restore_domain(info)
    m, bed = cfg.build()
    c = Cell(cfg, m, bed, w['qpos'][0])
    bed.h, bed.initial = w['loose'], w['initial_height']
    bed.stroke = bed.initial-.0106
    bed.depth, bed.fill, bed.lost = w['depth'][peak], 1., float(w['spill'])
    c.payload()
    bed.apply(m, 1.)
    d = c.data
    d.qpos[:], d.qvel[:], d.ctrl[:] = w['qpos'][peak], w['qvel'][peak], w['ctrl'][peak]
    mj.mj_forward(m, d)
    tool = d.body('tamper')
    finger_z = np.zeros(3)
    normal = np.zeros(3)
    shear = np.zeros(3)
    reaction = np.zeros(3)
    grip = np.zeros(3)
    heights = []
    palm = m.body('right_hand_mount').id
    palm_z = patch_sum = 0.
    for i, contact in enumerate(d.contact):
        a, b = m.geom_bodyid[contact.geom]
        if tool.id not in (a, b):
            continue
        other, sign = (a, 1) if b == tool.id else (b, -1)
        local = np.empty(6)
        mj.mj_contactForce(m, d, i, local)
        axes = sign*contact.frame.reshape(3, 3)
        force = axes.T @ local[:3]
        if other == m.body('basket').id:
            reaction += force
            patch_sum += local[0]
        elif other == palm:
            palm_z -= force[2]
        elif other in c.right:
            digit = c.right[other]
            grip[digit] += local[0]
            finger_z[digit] -= force[2]
            normal += axes[0]*local[0]
            shear += axes[1:].T @ local[1:3]
            heights.append(float((contact.pos-tool.xpos) @ tool.xmat.reshape(3, 3)[:, 2])*1000)
        else:
            raise ValueError(f'Unexpected support from {m.body(other).name}')
    np.testing.assert_allclose(grip, w['right_n'][peak], rtol=0., atol=1e-4)
    np.testing.assert_allclose(patch_sum, w['tamp_n'][peak], rtol=0., atol=1e-4)
    wrist = d.body('right_wrist_yaw_link').xpos
    elbow = d.body('right_elbow_link').xpos
    arm = elbow-wrist
    return dict(peak_ms=int(peak), palm_down_N=float(palm_z), fingers_down_N=finger_z.tolist(),
                normal_down_N=float(-normal[2]), friction_down_N=float(-shear[2]),
                fingers_net_down_N=float(finger_z.sum()), tool_weight_N=float(-m.body('tamper').mass[0]*m.opt.gravity[2]),
                coffee_vertical_N=float(reaction[2]), coffee_lateral_N=float(np.linalg.norm(reaction[:2])),
                grip_height_mm=[min(heights), max(heights)],
                wrist_xy_offset_mm=float(1000*np.linalg.norm((wrist-tool.xpos)[:2])),
                forearm_from_vertical_deg=float(np.degrees(np.arctan2(np.linalg.norm(arm[:2]), arm[2]))))


def review(folder):
    info = json.loads((folder/'result.json').read_text())
    audit = json.loads((folder/'audit.json').read_text())
    if info['environment'] != 'barista-cell-3.2' or any(audit['inputs'][k] != digest(folder/k)
            for k in ('world.npz', 'result.json')):
        raise ValueError('Expected unchanged Cell 3.2 evidence')
    with np.load(folder/'world.npz') as data:
        w = {k: data[k] for k in ('qpos', 'qvel', 'ctrl', 'loose', 'initial_height', 'depth', 'spill',
                                   'tamp_n', 'right_n', 'base_n', 'heel_n', 'fields')}
    q, loads = w['qpos'], w['tamp_n']
    start, end = np.flatnonzero(loads > 0.)[[0, -1]]
    peak = int(loads.argmax())
    basket = Rotation.from_quat(q[:, [57, 58, 59, 56]])
    relative = basket.inv().apply(q[:, 60:63]-q[:, 53:56])*1000
    low = int(start+relative[start:end+1, 2].argmin())
    h = w['fields'][-1]*1000
    pre = w['loose']*1000+1000*FLOOR
    report = dict(seed=info['domain']['seed'], start_ms=int(start), last_contact_ms=int(end), low_ms=low,
                  down_after_contact_mm=float(relative[start, 2]-relative[low, 2]),
                  below_lip_mm=float(1000*LIP-relative[low, 2]),
                  near_peak_ms=int((loads > .90*loads.max()).sum()),
                  travel_xy_mm=float(np.linalg.norm(relative[start:end+1, :2]-relative[start, :2], axis=1).max()),
                  base_N=float(w['base_n'][peak]), heel_N=float(w['heel_n'][peak]),
                  final_below_lip_mm=float(1000*LIP-h.mean()), final_layer_mm=float(h.mean()-1000*FLOOR),
                  grid_mean_settlement_mm=float(pre.mean()-h.mean()), model_fraction=info['mean_fraction'],
                  max_relative_tilt_deg=info['max_tilt_deg'], **load_path(info, w, peak))
    return report, w, relative


def diagram(dest, report, w, relative):
    """Annotated section, mm at equal axis scale. Not a new render or a reference puck."""
    image = Image.new('RGB', (1350, 675), '#101922')
    draw = ImageDraw.Draw(image)

    def label(x, y, s, size=20, color='#e5edf4', bold=False, anchor='lm'):
        draw.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    label(35, 40, 'ТЕМПИРОВАНИЕ  /  РАЗРЕЗ КОРЗИНЫ', 28, bold=True)
    label(1310, 40, f"Cell 3.2    ·    H2    ·    {report['seed']}", 21, anchor='rm')
    label(35, 81, 'По записи симуляции. Масштаб X и Z одинаковый. Показано основание темпера без ручки.', 19, '#b7c8d6')
    mm = 6.1
    rim = 283
    cut = np.flatnonzero(POINTS[:, 1] == np.min(POINTS[POINTS[:, 1] > 0, 1]))
    for col, (name, i, row) in enumerate([
        ('Первое касание', report['start_ms'], 'Вершина горки'),
        ('Нижняя точка', report['low_ms'], f"Вход за край: {report['below_lip_mm']:.2f} мм"),
        ('После снятия нагрузки', len(relative)-1, f"До края в среднем: {report['final_below_lip_mm']:.2f} мм")]):
        x = 225+col*450
        label(x, 134, name, 23, bold=True, anchor='mm')
        label(x, 165, f'{i/1000:.3f} с', 17, '#92adc4', anchor='mm')
        down = lambda z: rim+(1000*LIP-z)*mm  # noqa: E731
        base = down(1000*FLOOR)
        draw.line([(x-186, rim), (x-171, base), (x+171, base), (x+186, rim)], '#91a5b8', 6)
        strain = w['depth'][i]/(w['initial_height']-.0106)
        h = w['loose']+FLOOR
        surface = h-strain[ZONE]*np.maximum(h-.0106, 0.)
        for k in cut:
            cx = x+mm*POINTS[k, 0]*954
            draw.rectangle((cx-5.8, down(surface[k]*1000), cx+5.8, base-3), '#aa7145')
        if col < 2:
            face = down(relative[i, 2])
            draw.rectangle((x-29*mm, face-11*mm, x+29*mm, face), '#d0dbe4')
            draw.line((x-29*mm, face, x+29*mm, face), '#52ebbe', 3)
        draw.line((x-207, rim, x+207, rim), '#ffbf63', 2)
        label(x, 554, row, 20, '#ffbf63', anchor='mm')
    label(35, 606, f"Глубина до сетки: {(LIP-FLOOR)*1000:.2f} мм    ·    Толщина слоя после нажатия: {report['final_layer_mm']:.2f} мм", 21, bold=True)
    label(35, 644, 'Схема: оранжевая линия — верхний край; тонкие стенки и небольшие углы наклона упрощены.', 17, '#b7c8d6')
    with dest.open('xb') as f:
        image.save(f, format='PNG')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    index = json.loads((args.root/'index.json').read_text())
    args.output.mkdir(exist_ok=False, parents=True)
    rows = []
    for item in index['episodes']:
        row, w, rel = review(args.root/item['episode'])
        if row['seed'] == 831091:
            diagram(args.output/'section.png', row, w, rel)
        rows.append(row)
    with (args.output/'measurements.json').open('x') as out:
        json.dump(rows, out, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
