"""Render a BareStation replay at ×1. MuJoCo depth is for display only."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from coforobo_h2.stereo import EYES
from PIL import Image, ImageChops, ImageDraw, ImageFont

from coforobo.audit.video import FPS, depth_rgb, encode
from coforobo.env.bare import BareStation
from coforobo.env.bed import FLOOR, POINTS, ZONE
from coforobo.env.press_cell import DOSE, LIP, R
from coforobo.rendering import FLECKS, SurfaceView, falling_grounds, ground_flecks, particle_frames, split_packets
from coforobo.scene.tools import tamper
from coforobo.scene.tools.portafilter import BASKET_WALL
from coforobo.util import load

INK, PANEL, WHITE, DIM, TEAL = '#0c141d', '#142331', '#f2f6fa', '#b4c6d6', '#54e3bf'
WIDTH, HEIGHT, MAIN, GAP = 1600, 900, 960, 6
SIDE = WIDTH - MAIN - GAP
SECTION_TOP = 456

# Display references, not controller settings or universal brewing criteria.
IDEAL_FORCE_N = 100.
GREEN, GOLD = '#57e89b', '#ffcc75'
FORCE_STOPS = (
    (0., (119, 181, 255)),
    (.75, (75, 204, 255)),
    (1., (87, 232, 155)),
    (1.15, (255, 191, 99)),
    (1.35, (255, 115, 108)),
)


@lru_cache(maxsize=24)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    for path in (f'/usr/share/fonts/google-noto/NotoSans-{weight}.ttf',
                 f'DejaVuSans{"-Bold" if bold else ""}.ttf'):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise RuntimeError('Install Noto Sans or DejaVu Sans for Cyrillic text')


def label(draw, x, y, text, size, color=WHITE, bold=False, anchor='lm'):
    draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)


def touch_force_color(value):
    # Display anchors in N, shared by both hands; not control thresholds.
    if value < .05:
        return '#535f6c'
    if value < 2:
        return '#48beff'
    if value < 6:
        return TEAL
    return '#ffbf63' if value < 11 else '#ff827a'


def hands_overlay(image, hands, scale=1):
    draw = ImageDraw.Draw(image, 'RGBA')
    for x, name, hand in zip((10*scale, image.width-238*scale), ('Левая', 'Правая'), hands, strict=True):
        draw.rounded_rectangle((x, 10*scale, x+228*scale, 145*scale), 10*scale, fill=(12, 20, 29, 224))
        label(draw, x+12*scale, 30*scale, name, 17*scale, bold=True)
        label(draw, x+216*scale, 30*scale, f'{hand.sum():.1f} Н', 17*scale, TEAL, True, 'rm')
        for j, title in enumerate(('Бол.', 'Сред.', 'Указ.', 'Ладонь')):
            cx = x+(30+55*j)*scale
            label(draw, cx, 55*scale, title, 13*scale, DIM, anchor='mm')
            cells = hand[7*j:7*j+7] if j < 3 else hand[21:]
            for k, force in enumerate(cells):
                if j == 3:
                    dx, dy, r = (k//4-1)*11, 74+(k%4)*11, 4
                else:
                    dx, dy = ((-6, 108), (6, 108), (-6, 96), (6, 96), (0, 72), (-6, 84), (6, 84))[k]
                    r = 5
                px, py, radius = cx+dx*scale, dy*scale, r*scale
                draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=touch_force_color(force))
            total = cells.sum()
            color = touch_force_color(total) if total >= .05 else DIM
            label(draw, cx, 129*scale, f'{total:.1f}', 15*scale, color, True, 'mm')


def head_rgb(view, data, *, top, bottom):
    view.update_scene(data, camera=EYES[0])
    # Enlarge the workstation within the wide-angle head image, before rasterization.
    for camera in view.scene.camera:
        span = camera.frustum_top - camera.frustum_bottom
        camera.frustum_top, camera.frustum_bottom = top*span, bottom*span
    return view.render()


def head_views(view, data):
    """One camera, pose and frustum for both renders; no annotations on the RGB-D pair."""
    rgb = head_rgb(view, data, top=.18, bottom=-.40)
    view.renderer.enable_depth_rendering()
    try:
        depth = view.render()
    finally:
        view.renderer.disable_depth_rendering()
    return rgb, depth_rgb(depth)


def resize(rgb, size):
    return Image.fromarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))


def force_color(force, ideal=IDEAL_FORCE_N):
    """Blue below the target, bright green at the target, yellow/red above."""
    ratio = max(0., float(force))/max(ideal, 1e-9)
    for (a, ca), (b, cb) in zip(FORCE_STOPS, FORCE_STOPS[1:]):
        if ratio <= b:
            t = (ratio-a)/(b-a)
            return tuple(round(x+(y-x)*t) for x, y in zip(ca, cb))
    return FORCE_STOPS[-1][1]


# One of the two rows bordering the centre of the 32×32 height field.
CUT = np.flatnonzero(POINTS[:, 1] == POINTS[POINTS[:, 1] > 0, 1].min())


@lru_cache(maxsize=1)
def tamper_profiles():
    """Meridian silhouettes of the actual tamper meshes, in mm."""
    result = []
    parts = tamper.parts()
    for name in ('tamper_steel', 'tamper_walnut'):
        vertices = parts[name].vertices*1000
        radii = np.hypot(vertices[:, 0], vertices[:, 1])
        profile = {}
        for r, z in zip(radii, vertices[:, 2]):
            key = round(float(z), 3)
            profile[key] = max(profile.get(key, 0.), float(r))
        result.append(tuple(sorted(profile.items())))
    return tuple(result)


@lru_cache(maxsize=1)
def section_background():
    """Fixed basket-frame grid and mottled coffee columns; no noise between frames."""
    background = Image.new('RGB', (300, HEIGHT-SECTION_TOP), '#101d29')
    draw = ImageDraw.Draw(background)
    for x in range(0, 301, 30):
        draw.line((x, 0, x, background.height), '#192834')
    for y in range(0, background.height, 30):
        draw.line((0, y, 300, y), '#192834')
    rng = np.random.default_rng(128)
    shade = rng.uniform(.74, 1.24, len(POINTS))[CUT]
    grain = rng.normal(1., .16, (120, 192)) * np.repeat(shade, 6)
    coffee = Image.fromarray((grain[:, :, None]*[136, 76, 40]).clip(0, 255).astype('uint8'))
    return background, coffee


def draw_fork(image, data, origin, scale, aa, pads):
    """Look along the two rails from the operator, with +Y on the left."""
    draw = ImageDraw.Draw(image)
    for i, name in enumerate(('fork', 'fork_b')):
        load_n = pads[i] if pads is not None else None
        active = load_n is not None and load_n > .05
        for key in (name+'_blade', name):
            if key.endswith('_blade') and data.model.geom(name).dataid[0] < 0:
                continue  # Older box-only fork.
            geom, spec = data.geom(key), data.model.geom(key)
            if spec.dataid[0] >= 0:
                # The compiled mesh axes can differ from the grinder frame.
                mesh = spec.dataid[0]
                first = data.model.mesh_vertadr[mesh]
                vertices = data.model.mesh_vert[first:first+data.model.mesh_vertnum[mesh]]
                yz = vertices @ geom.xmat.reshape(3, 3)[1:].T
                half_y, half_z = np.ptp(yz, axis=0)*.5
            else:
                half_y, half_z = spec.size[1:]
            y, z = (geom.xpos-data.body('basket').xpos)[1:]
            x, cy = origin[0]-y*scale, origin[1]-z*scale
            w, h = half_y*scale, half_z*scale
            fill = '#37495a' if key == name else '#adbfce'
            draw.rounded_rectangle((x-w, cy-h, x+w, cy+h), 2*aa, fill, '#b8ccdd', aa)
            if key == name and active:
                draw.line((x-w+2*aa, cy-h, x+w-2*aa, cy-h), TEAL, 2*aa)
        if load_n is not None:
            label(draw, x, 415*aa, f'{load_n:.1f} Н'.replace('.', ','), 16*aa, TEAL if active else DIM, True, 'mm')


def cutaway(data, surface, color, height_mm, *, dosing_ms=None, flowing=False, pads=None, particles=None):
    """Draw a basket-frame meridian, in mm. Supersample the thin steel edges."""
    background, coffee = section_background()
    aa = 3
    image = Image.new('RGBA', (background.width*aa, background.height*aa))
    draw = ImageDraw.Draw(image)
    basket = data.body('basket')
    rb = basket.xmat.reshape(3, 3)
    dosing = dosing_ms is not None
    tool = data.geom('spout') if dosing else data.body('tamper')
    rotation = rb.T
    cut = CUT
    if dosing:
        # Slice transverse to both tines, sampling the same recorded coffee field.
        normal = rb[:, 2]
        across = np.cross([1., 0., 0.], normal)
        across /= np.linalg.norm(across)
        rotation = np.stack((across, np.cross(normal, across), normal))
        xy = POINTS[CUT, :1]*(across @ rb[:, :2])
        cut = np.argmin(np.sum((xy[:, None]-POINTS)**2, axis=2), axis=1)
    pos = rotation @ (tool.xpos-basket.xpos)*1000
    axis = rotation @ tool.xmat.reshape(3, 3)[:, 2]
    # The tool is a solid of revolution. Yaw must not narrow its silhouette.
    angle = np.arctan2(axis[0], axis[2])
    c, s = np.cos(angle), np.sin(angle)
    floor = FLOOR*1000
    if dosing:
        scale, floor_y = 3.5*aa, 360*aa
    else:
        steel, walnut = tamper_profiles()
        scale, floor_y = min(3.1, 390/(pos[2]+walnut[-1][0]-floor))*aa, 408*aa

    def point(x, z):
        return round(150*aa+x*scale), round(floor_y-(z-floor)*scale)

    def tool_point(x, z):
        return point(pos[0]+c*x+s*z, pos[2]+c*z-s*x)

    # Clip the recorded columns to the tapered screen, not a rectangular block.
    radius = R*1000
    edges = np.linspace(-radius, radius, len(cut)+1)
    top = [point(x, surface[i]*1000) for i, pair in zip(cut, zip(edges, edges[1:])) for x in pair]
    # Intersect the field with the inner wall so an empty/low dose cannot paint
    # the sloping corners of the basket as coffee.
    left, right = point(-radius, 0)[0], point(radius, 0)[0]
    if np.max(surface[cut]) > FLOOR:
        mask = Image.new('L', image.size)
        ImageDraw.Draw(mask).polygon(top+[(right, floor_y), (left, floor_y)], 255)
        wall = Image.new('L', image.size)
        base = [(radius, 15), (radius, -21.8), (27.8, -24.8), (26.8, floor)]
        bottom = [point(x, z) for x, z in base]+[point(-x, z) for x, z in reversed(base)]
        ImageDraw.Draw(wall).polygon(bottom, 255)
        bounds = (left, floor_y-120*aa, right, floor_y)
        texture = coffee.resize((right-left, 120*aa))
        image.paste(texture, bounds, ImageChops.multiply(mask, wall).crop(bounds))
        draw.line(top, '#f2ad6c', aa)

    for sign in (-1, 1):
        # Outer retaining collar, locking tabs and thin inner basket wall.
        collar = [(30, -3.4), (38, -3.4), (39, -5), (35, -8), (35, -20), (33, -21), (30, -21)]
        draw.polygon([point(sign*r, z) for r, z in collar], '#60778a', '#9cb2c3', aa)
        draw.polygon([point(sign*r, z) for r, z in BASKET_WALL], '#aec3d4', '#e1ecf5', aa)
    draw.line((point(-26.8, floor), point(26.8, floor)), '#bcd1de', 3*aa)
    for x in range(-24, 25, 3):
        draw.line((point(x, floor), point(x+1.3, floor)), '#4d6170', aa)

    def material(profile, stops):
        # Shade across each mesh ring, keeping the highlight inside the mesh outline.
        z, radius = np.array(profile).T
        outline = [tool_point(-r, h) for h, r in profile]+[tool_point(r, h) for h, r in reversed(profile)]
        mask = Image.new('L', image.size)
        ImageDraw.Draw(mask).polygon(outline, 255)
        bounds = mask.getbbox()
        if not bounds:
            return
        x0, y0, x1, y1 = bounds
        x = (np.arange(x0, x1)-150*aa)/scale-pos[0]
        y = (floor_y-np.arange(y0, y1)[:, None])/scale+floor-pos[2]
        u = (c*x-s*y)/np.interp(s*x+c*y, z, radius).clip(.1)
        palette = np.array(stops)
        rgb = np.stack([np.interp(u, palette[:, 0], channel) for channel in palette[:, 1:].T], axis=-1)
        image.paste(Image.fromarray(rgb.astype('uint8')), bounds, mask.crop(bounds))
        draw.line(outline, tuple(stops[1][1:]), aa)

    metal = [(-1, 104, 127, 145), (-.7, 233, 244, 251), (-.25, 158, 180, 195),
             (.45, 98, 120, 142), (.85, 200, 219, 231), (1, 137, 161, 181)]
    if dosing:
        # Schematic grinder housing above the actual discharge lip.
        radius_mm, half_mm = data.model.geom('spout').size[:2]*1000
        material([(-half_mm, radius_mm), (half_mm, radius_mm)], metal)
        material([(half_mm, 10), (half_mm+3, 11), (half_mm+14, 25), (half_mm+17, 26), (60, 26)],
                 [(-1, 48, 62, 78), (-.65, 92, 113, 132), (.5, 37, 51, 67), (1, 65, 83, 98)])
        material([(half_mm+16, 26), (half_mm+19, 26)], metal)
        draw.line((tool_point(-radius_mm, -half_mm), tool_point(radius_mm, -half_mm)), '#5a7081', 2*aa)
        if flowing or particles is not None:
            if particles is None:
                xyz = falling_grounds(data, surface, dosing_ms)
                particles = np.column_stack((xyz, np.full(len(xyz), .0012)))
            air, _ = split_packets(particles)
            xyz, half_sizes, shades = ground_flecks(air, max(1, len(air)*FLECKS))
            grains = (xyz-basket.xpos) @ rotation.T*1000
            for (x, _, z), half, shade in zip(grains, half_sizes, shades, strict=True):
                if abs(x) > 40 or z < FLOOR*1000 or z+half*1000 > pos[2]-half_mm:
                    continue
                px, py = point(x, z)
                h = half*1000*scale
                brown = ('#a55d31', '#834626', '#ba7040', '#6b3b20')[shade % 4]
                draw.rectangle((px-h, py-h, px+h, py+h), brown)
    else:
        material(walnut, [(-1, 80, 39, 21), (-.55, 187, 109, 59), (-.2, 152, 74, 39),
                          (.65, 87, 40, 23), (1, 130, 69, 38)])
        material(steel, metal)
        draw.line((tool_point(-28.6, 0), tool_point(28.6, 0)), color, 3*aa)
    # Side pointers keep the reference legible even when the foot covers it.
    y = point(0, floor+height_mm)[1]
    for x in range(17, 283, 13):
        draw.line((x*aa, y, (x+7)*aa, y), GOLD, 2*aa)
    for x, dx in ((8, 8), (292, -8)):
        draw.polygon([(x*aa, y-5*aa), (x*aa, y+5*aa), ((x+dx)*aa, y)], GOLD)
    # Preserve the measured projected tilt (no magnification); the grid and
    # stationary fork stay level. The numeric readout includes both tilt axes.
    origin = point(0, 0)
    tilt = np.degrees(np.arctan2(rotation[0, 2], rotation[2, 2]))
    image = image.rotate(tilt, Image.Resampling.BILINEAR, center=origin)
    if dosing:
        draw_fork(image, data, origin, scale*1000, aa, pads)
    result = background.copy()
    layer = image.resize(background.size, Image.Resampling.LANCZOS)
    result.paste(layer, mask=layer)
    return result


def section_panel(data, surface, value, target, height_mm, *, history=None, settled=False, dosing_ms=None, pads=None, particles=None):
    """Shared mass/force and height display. These diagnostics never enter observations."""
    panel = Image.new('RGB', (SIDE, HEIGHT-SECTION_TOP), PANEL)
    draw = ImageDraw.Draw(panel)
    dosing = dosing_ms is not None
    title, unit = ('Выдано кофе', 'г') if dosing else ('Сила на кофе', 'Н')
    color = DIM if value <= .05 else force_color(value, target)
    panel.paste(cutaway(data, surface, color, height_mm, dosing_ms=dosing_ms, flowing=0 < value < target,
                        pads=pads, particles=particles))
    for y in (237, 369):
        draw.line((322, y, 611, y), '#354958', 2)
    label(draw, 322, 46, title, 19, DIM)
    label(draw, 322, 96, f'{value:.1f} {unit}'.replace('.', ','), 43, color, True)
    label(draw, 611, 100, f'Цель {target:g} {unit}', 16, GREEN, True, 'rm')

    # Fixed axes across the entire event, revealing only past samples.
    if history is not None:
        trace, elapsed = history
        chart = Image.new('RGB', (900, 270), PANEL)
        plot = ImageDraw.Draw(chart)
        factor = 222/max(target, trace.max())
        y = 243-target*factor
        for i in range(24, 876, 39):
            plot.line((i, y, i+21, y), GREEN, 5)
        plot.line((24, 243, 876, 243), '#425969', 4)
        indices = np.r_[np.arange(0, elapsed, 10), elapsed]
        points = list(zip(24+852*indices/max(1, len(trace)-1), 243-trace[indices]*factor))
        px, py = points[-1]
        plot.polygon([(24, 243), *points, (px, 243)], '#1c394c')
        for a, b, sample in zip(points, points[1:], trace[indices[1:]]):
            plot.line((a, b), force_color(sample, target), 9)
        plot.ellipse((px-15, py-15, px+15, py+15), fill=color, outline=WHITE, width=3)
        panel.paste(chart.resize((300, 90), Image.Resampling.LANCZOS), (316, 140))

    current_mm = max(0., (float(np.mean(surface))-FLOOR)*1000)
    label(draw, 322, 261, 'Средняя толщина слоя', 19, DIM)
    label(draw, 322, 301, f'{current_mm:.1f} мм'.replace('.', ','), 35, WHITE, True)
    for x in (323, 336, 349):
        draw.line((x, 343, x+7, 343), GOLD, 2)
    reference = 'Край корзины' if dosing else 'Итог' if settled else 'Цель'
    label(draw, 366, 342, f'{reference}  {height_mm:.1f} мм'.replace('.', ','), 18, GOLD, True)
    tilt = np.degrees(np.arccos(np.clip(data.body('basket').xmat[8], -1., 1.)))
    label(draw, 322, 404, 'Наклон холдера', 19, DIM)
    label(draw, 611, 403, f'{tilt:.2f}°'.replace('.', ','), 26, WHITE, True, 'rm')
    return panel


def dose_window(dose):
    """The pose at ms precedes that tick's dose update. Include approach and settling."""
    rising = np.flatnonzero(np.diff(dose) > 0)
    if not len(rising):
        return 0, np.empty(0)
    start = max(0, rising[0]+1-600)
    fill = np.r_[0., dose[:-1]]
    return start, fill[start:rising[-1]+1002]*(DOSE*1000)


def dosing_surface(fields, dose, ms):
    """Interpolate the 100 ms height samples by delivered dose, never before flow."""
    i, offset = divmod(ms, 100)
    if not offset or i+1 == len(fields) or (i+1)*100 > len(dose):
        return fields[i]
    low = dose[i*100-1] if i else 0.
    high = dose[i*100+99]
    if high <= low:
        return fields[i]
    fraction = (dose[ms-1]-low)/(high-low)
    return fields[i]+fraction*(fields[i+1]-fields[i])


def compose(view, data, ms, hands, start_z, panel=None):
    frame = Image.new('RGB', (WIDTH, HEIGHT), INK)
    draw = ImageDraw.Draw(frame)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 304, -29, 1.34
    cam.lookat[:] = [.29, .105, 1.363]
    view.update_scene(data, camera=cam)
    frame.paste(Image.fromarray(view.render()), (0, 0))
    draw.rounded_rectangle((22, 22, 240, 76), 11, fill=INK)
    label(draw, 42, 48, f'{ms/1000:05.2f} с', 24, bold=True)
    draw.line((152, 36, 152, 62), fill='#324757', width=2)
    label(draw, 194, 48, '×1', 23, TEAL, True, 'mm')

    center = data.body('basket').xpos
    lift = center[2] - start_z
    cam.azimuth, cam.elevation, cam.distance = 268, -13, .35
    cam.lookat[:] = center + [-.063, -.050, .042 - .44*lift]
    if center[1] > .13:
        cam.azimuth, cam.elevation, cam.distance = 302, -22, .61
        cam.lookat[:] = [.38, .225, 1.22]
    view.update_scene(data, camera=cam)
    detail = resize(view.render()[66:834], (380, 304))
    draw.rounded_rectangle((555, 571, 940, 880), 13, fill=INK)
    mask = Image.new('L', detail.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 379, 303), 10, fill=255)
    frame.paste(detail, (558, 574), mask)

    if panel is None:
        rgb, depth = head_views(view, data)
    else:
        rgb = head_rgb(view, data, top=.18, bottom=-.40)
    head = resize(rgb[110:791], (SIDE, 450))
    hands_overlay(head, hands)
    x = MAIN + GAP
    frame.paste(head, (x, 0))
    if panel is not None:
        frame.paste(panel, (x, SECTION_TOP))
    else:
        draw.rectangle((x, SECTION_TOP, WIDTH, HEIGHT), fill=PANEL)
        for offset, image in ((10, rgb), (322, depth)):
            frame.paste(resize(image, (302, 283)), (x+offset, 497))
        draw.line((x+18, 821, WIDTH-18, 821), fill='#324757', width=2)
        fingers = np.count_nonzero(hands[0, :21].reshape(3, 7).sum(axis=1) > .05)
        label(draw, x+18, 858, f'Контакт пальцев: {fingers} из 3', 21, TEAL, True)
        label(draw, x+616, 858, f'Подъём: {round(1000*lift)} мм', 21, WHITE, True, 'rm')
    return frame


def frames(folder, duration_ms=None, *, first_person=False, start_ms=0,
           ideal_force=IDEAL_FORCE_N, target_height_mm=None):
    info = load(folder/'initial.json')
    with np.load(folder/'world.npz') as world, np.load(folder/'packets.npz') as packets:
        qpos, dose, fields = world['qpos'], world['dose'], world['fields']
        touch = packets['touch']
        clouds = particle_frames(world)
        tamp = world['tool_forces'][:, 2, 2] if 'tool_forces' in world else world.get('tamp_n', np.zeros(len(qpos)))
        depth = world.get('depth')
        fork_pads = world.get('fork_pads_n')
        final_surface = world.get('final_surface', fields[-1])
        if float(packets['dt']) != .001 or touch.shape != (len(qpos), 2, 33) or len(dose) != len(qpos):
            raise ValueError('Expected synchronized 1 kHz pose and Dex3-1 recordings')
    if not np.isfinite(ideal_force) or ideal_force <= 0:
        raise ValueError('Force reference must be positive')
    settled = target_height_mm is None
    if settled:
        target_height_mm = (float(np.mean(final_surface))-FLOOR)*1000
    elif not 0 < target_height_mm <= (LIP-FLOOR)*1000:
        raise ValueError('Target height must be inside the basket')
    dose_begin, grams = dose_window(dose)
    active = np.flatnonzero(tamp > .05)
    if len(active):
        first, last = active[0], active[-1]
        begin, end = max(0, first-1000), min(len(qpos), last+1400)
        trace = np.maximum(0., tamp[begin:end])
        # Grounds.surface(): each of seven loaded zones caps its own columns.
        # Replay the 1 kHz depth between the 100 ms height snapshots.
        loose = fields[first//100]
        peaks = np.full(7, FLOOR)
        np.maximum.at(peaks, ZONE, loose)
    stop = len(qpos) if duration_ms is None else start_ms+duration_ms
    if not 0 <= start_ms < stop <= len(qpos):
        raise ValueError('Requested interval outside the recording')
    model, _ = BareStation.from_record(info['domain']).build()
    width = WIDTH if first_person else MAIN
    model.vis.global_.offwidth, model.vis.global_.offheight = width, HEIGHT
    data = mj.MjData(model)
    with mj.Renderer(model, height=HEIGHT, width=width) as renderer:
        view = SurfaceView(renderer)
        start_z = float(qpos[0, model.joint('portafilter').qposadr.item()+2])
        for ms in range(start_ms, stop, 1000//FPS):
            data.qpos[:] = qpos[ms]
            mj.mj_forward(model, data)
            surface = fields[ms//100]
            particles = None if clouds is None else clouds[ms//100]
            panel = None
            if len(active) and begin <= ms < end:
                if depth is not None and ms >= first:
                    surface = np.minimum(loose, (peaks-depth[ms])[ZONE])
                panel = section_panel(data, surface, trace[ms-begin], ideal_force, target_height_mm,
                                      history=(trace, ms-begin), settled=settled)
            elif dose_begin <= ms < dose_begin+len(grams):
                elapsed = ms-dose_begin
                if clouds is None:
                    surface = dosing_surface(fields, dose, ms)
                pads = None if fork_pads is None else fork_pads[max(0, ms-19):ms+1].mean(axis=0)
                panel = section_panel(data, surface, grams[elapsed], DOSE*1000, (LIP-FLOOR)*1000,
                                      history=(grams, elapsed), dosing_ms=ms, pads=pads, particles=particles)
            view.set(model, surface, dose[ms-1] if ms else 0., ms, particles)
            hands = touch[max(0, ms-19):ms+1].mean(axis=0)
            if first_person:
                frame = Image.fromarray(head_rgb(view, data, top=.045, bottom=-.285))
                hands_overlay(frame, hands, scale=2)
                if panel is not None:
                    frame.paste(panel, (WIDTH-panel.width-16, HEIGHT-panel.height-16))
                yield frame
            else:
                yield compose(view, data, ms, hands, start_z, panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start-ms', type=int, default=0, help='Start at this replay timestamp')
    parser.add_argument('--duration-ms', type=int)
    parser.add_argument('--first-person', action='store_true', help='Head camera with tactile and process overlays')
    parser.add_argument('--ideal-force', type=float, default=IDEAL_FORCE_N,
                        help='Display-only tamping force reference in N (green)')
    parser.add_argument('--target-height-mm', type=float,
                        help='Puck thickness target from basket floor; otherwise show the final reading')
    args = parser.parse_args()
    output = args.output
    if output.suffix not in ('.mp4', '.webm'):
        parser.error('Output must be an MP4 or WebM file')
    if output.exists() or output.with_suffix('.partial'+output.suffix).exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    encode(output, frames(args.folder, args.duration_ms, first_person=args.first_person, start_ms=args.start_ms,
                          ideal_force=args.ideal_force, target_height_mm=args.target_height_mm))


if __name__ == '__main__':
    main()
