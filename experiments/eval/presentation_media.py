"""Showcase media for the presentation: stereo RGB-D comparison and pi-agent MCP collage."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2.stereo import FOCAL as HEAD_FOCAL
from PIL import Image, ImageDraw, ImageFont

from coforobo.audit.video import depth_rgb, encode
from coforobo.env.bare import BareStation
from coforobo.perception import stereo_rgbd as stereo
from coforobo.rendering import Eyes, SurfaceView
from mcp_flow import depth as head_depth
from mcp_flow.views import InspectionCamera

INK, PANEL, WHITE, DIM, TEAL = '#0c141d', '#142331', '#f2f6fa', '#b4c6d6', '#54e3bf'
FPS = 25
SPEED = 2.0
WIDTH, HEIGHT = 1120, 800
BAR = 82
STILL_W, STILL_H, GAP = 784, 560, 24
VIEW_CROP = 128  # rectified H2 stereo output starts after the matching margin

# Pauses in branch b018: the agent's own observations and decisions from actions[].reason.
PAUSES = (
    (0, 'Старт: осмотр сцены',
     'Ручка рожка: +40°, точка (277, −16, 1057) мм. Захожу сверху раскрытой левой кистью.'),
    (8000, 'Захват и выравнивание',
     'Три пальца держат ручку, наклон ~9° снят корпусом. Обхожу вилку слева и завожу корзину под сопло.'),
    (12550, 'Проверка посадки на вилку',
     'Центр совпал, корзина на вилке, но кисть закрывает кнопку. Отвожу корзину и разворачиваю ручку.'),
    (19000, 'Посадка на обе направляющие',
     'Обе направляющие нагружены, дожим 0.85 мм. Усиливаю указательный и подвожу правую кисть к кнопке.'),
    (27330, 'Правая кисть у кнопки',
     'Корзина устойчиво стоит на вилке. Нажимаю кнопку; после контакта 1.27 Н отпускаю и жду поток.'),
    (30430, 'Помол пошёл',
     'Видны жёлтая лампа и поток кофе. Освобождаю кнопку и жду дозу 4 с.'),
    (34780, 'Помол окончен',
     'Поток остановлен, в корзине горка кофе. Снимаю нагрузку с вилки и вывожу корзину.'),
    (39330, 'Перенос к коврику',
     'Правая рука убрана с пути. Поворачиваю корпус под −10° и несу корзину к центру коврика.'),
    (43030, 'Стабилизация над ковриком',
     'Корзина над ковриком выдержана 1.7 с. Отдельно снижаю и разравниваю кофе короткими ходами.'),
    (45020, 'Распределение кофе',
     'Слой разровнен поперечными движениями. Опускаю корзину до коврика и раскрываю правую кисть.'),
    (47020, 'Фрагмент завершён',
     'Корзина с разровненным кофе на коврике, правая кисть раскрыта. Дальше — захват темпера.'),
)
END_TICK = PAUSES[-1][0]
PAUSE_SECONDS = 3.2


@lru_cache(maxsize=32)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    weight = 'Bold' if bold else 'Regular'
    for path in (f'/usr/share/fonts/google-noto/NotoSans-{weight}.ttf',
                 f'DejaVuSans{"-Bold" if bold else ""}.ttf'):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    raise RuntimeError('Install Noto Sans or DejaVu Sans for Cyrillic text')


def label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, size: int, color: str = WHITE,
          bold: bool = False, anchor: str = 'lm') -> None:
    draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)


def save_image(path: Path, image: Image.Image, quality: int = 92) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    image.save(path, quality=quality)


def stereo_photos(folder: Path, dest: Path, frame: int) -> None:
    """RGB and two depth maps from the same rectified H2 stereo frame."""
    with (folder/'frames.npz').open('rb') as file, np.load(file) as data:
        rgb = data['left'][frame, :, VIEW_CROP:]
        truth = data['z'][frame]
    with (folder/'sgbm.npz').open('rb') as file, np.load(file) as data:
        sgbm = stereo.depth(data['disparity'][frame])
    with (folder/'las2_h_masked.npz').open('rb') as file, np.load(file) as data:
        las2 = stereo.depth(data['disparity'][frame])
    save_image(dest/'09_h2_rgb.jpg', Image.fromarray(np.ascontiguousarray(rgb)))
    save_image(dest/'09_depth_sgbm.jpg', Image.fromarray(depth_rgb(sgbm)))
    save_image(dest/'09_depth_las2_h.jpg', Image.fromarray(depth_rgb(las2)))
    save_image(dest/'09_depth_gt.jpg', Image.fromarray(depth_rgb(truth)))


def initial_hopper(seed: Path, stereo_folder: Path, dest: Path) -> None:
    """Initial H2 pinhole view with the transparent grinder hopper visible."""
    info = json.loads((seed/'episode/initial.json').read_text(encoding='utf-8'))
    with (seed/'episode/world.npz').open('rb') as file, np.load(file) as world:
        qpos = world['qpos'][0]
    model, bed = BareStation.from_record(info['domain']).build()
    eyes = Eyes(model)
    pair = eyes.frame(qpos, bed.surface(), 0., 0)
    rgb = pair.rgb[0]
    baseline = float(np.linalg.norm(pair.origins[1]-pair.origins[0]))
    sgbm_depth, sgbm_valid = head_depth.estimate(pair)
    eyes.close()
    with (stereo_folder/'las2_h_masked.npz').open('rb') as file, np.load(file) as data:
        disp = data['disparity'][0]
    las2 = np.where(disp > 0, HEAD_FOCAL*baseline/np.where(disp > 0, disp, 1.), np.nan).astype('f')
    view = SurfaceView(mj.Renderer(model, height=rgb.shape[0], width=rgb.shape[1]))
    view.set(model, bed.surface(), 0., 0)
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_forward(model, data)
    view.update_scene(data, camera='head_left')
    view.renderer.enable_depth_rendering()
    try:
        truth = view.render()
    finally:
        view.renderer.disable_depth_rendering()
    view.close()
    save_image(dest/'09_h2_rgb.jpg', Image.fromarray(np.ascontiguousarray(rgb)))
    save_image(dest/'09_depth_sgbm.jpg', Image.fromarray(depth_rgb(np.where(sgbm_valid, sgbm_depth, np.nan))))
    save_image(dest/'09_depth_las2_h.jpg', Image.fromarray(depth_rgb(las2)))
    save_image(dest/'09_depth_gt.jpg', Image.fromarray(depth_rgb(truth)))


def tick_images(folder: Path, tick: int) -> tuple[Path, Path]:
    for line in (folder/'events.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        response = row.get('response') or {}
        images = row.get('images') or []
        if response.get('tick') == tick and len(images) >= 2:
            return folder/images[0], folder/images[1]
    raise ValueError(f'No collage + left-eye observation at tick {tick}')


def agent_view(seed: Path, dest: Path) -> None:
    """Still of both images the MCP server returned to pi-agent at t=8.0 s."""
    collage_path, eye_path = tick_images(seed, 8000)
    collage = Image.open(collage_path).convert('RGB')
    eye = Image.open(eye_path).convert('RGB')
    if collage.size != (STILL_W, STILL_H):
        raise ValueError(f'Unexpected collage size {collage.size}')
    width = 2*GAP+STILL_W+eye.width
    canvas = Image.new('RGB', (width, 72+STILL_H+GAP), INK)
    draw = ImageDraw.Draw(canvas)
    label(draw, GAP+4, 34, 'Что видит pi-agent', 26, WHITE, True)
    label(draw, width-GAP-4, 36, 'MCP: коллаж A–D и левый глаз H2', 17, DIM, anchor='rm')
    for x, image in ((GAP, collage), (2*GAP+STILL_W, eye)):
        y = 72
        canvas.paste(image, (x, y))
        draw.rectangle((x-1, y-1, x+image.width, y+image.height), outline='#324757', width=2)
    label(draw, 2*GAP+STILL_W+2, 548, 'Левый глаз H2', 21, WHITE, True)
    label(draw, 2*GAP+STILL_W+2, 580, 'тот же момент, t = 8.0 с', 16, DIM)
    label(draw, 2*GAP+STILL_W+2, 608, 'кадр 784×560 и 544×448', 16, TEAL)
    save_image(dest/'08_pi_agent_view.jpg', canvas)


def frame_canvas(collage: Image.Image, tick: int, *, pause: tuple[str, str] | None = None) -> Image.Image:
    canvas = Image.new('RGB', (WIDTH, HEIGHT+BAR), INK)
    canvas.paste(collage, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line((0, HEIGHT, WIDTH, HEIGHT), fill='#263948', width=2)
    if pause is None:
        label(draw, 20, HEIGHT+BAR//2, 'pi-agent · MCP · коллаж A–D', 17, DIM)
        label(draw, WIDTH-20, HEIGHT+BAR//2, f't = {tick/1000:05.2f} с · ×2', 17, WHITE, True, 'rm')
    else:
        title, body = pause
        label(draw, 20, HEIGHT+24, title, 20, WHITE, True)
        label(draw, 20, HEIGHT+55, body, 17, WHITE)
        label(draw, WIDTH-20, HEIGHT+24, f't = {tick/1000:05.2f} с', 16, TEAL, True, 'rm')
    return canvas


class CollageRenderer:
    def __init__(self, branch: Path) -> None:
        info = json.loads((branch/'initial.json').read_text(encoding='utf-8'))
        self.model, _ = BareStation.from_record(info['domain']).build()
        with (branch/'world.npz').open('rb') as file, np.load(file) as world:
            self.qpos = world['qpos']
            self.dose = world['dose']
            self.fields = world['fields']
        self.data = mj.MjData(self.model)
        self.data.qpos[:] = self.qpos[0]
        mj.mj_forward(self.model, self.data)
        self.camera = InspectionCamera(self.model, self.data)
        self.camera.renderer = SurfaceView(self.camera.renderer)
        self.cache: dict[int, Image.Image] = {}

    def frame(self, tick: int) -> Image.Image:
        tick = min(max(tick, 0), len(self.qpos)-1)
        if tick in self.cache:
            return self.cache[tick]
        self.data.qpos[:] = self.qpos[tick]
        mj.mj_forward(self.model, self.data)
        surface = self.fields[min(tick//100, len(self.fields)-1)]
        fill = float(self.dose[tick-1]) if tick else 0.
        self.camera.renderer.set(self.model, surface, fill, tick, None)
        _, visible, _ = self.camera.render(self.data, None, tick=tick)
        image = Image.fromarray(visible)
        self.cache[tick] = image
        return image

    def close(self) -> None:
        self.camera.renderer.close()


def agent_run(seed: Path, dest: Path) -> None:
    """Animated pi-agent collage from branch b018, with decision pauses."""
    output = dest/'08_pi_agent_run.webm'
    if output.exists() or output.with_suffix('.partial.webm').exists():
        raise FileExistsError(output)
    branch = seed/'branches'/'b018'
    renderer = CollageRenderer(branch)
    pause_by_tick = {tick: (title, body) for tick, title, body in PAUSES}
    pause_frames = round(PAUSE_SECONDS*FPS)
    step_ms = round(1000*SPEED/FPS)
    pause_ticks = [tick for tick, _, _ in PAUSES]

    def frames():
        try:
            for start, end in zip(pause_ticks, pause_ticks[1:], strict=False):
                if start in pause_by_tick:
                    title, body = pause_by_tick[start]
                    frame = frame_canvas(renderer.frame(start), start, pause=(title, body))
                    for _ in range(pause_frames):
                        yield frame
                for tick in range(start, end, step_ms):
                    yield frame_canvas(renderer.frame(tick), tick)
            final = pause_ticks[-1]
            title, body = pause_by_tick[final]
            frame = frame_canvas(renderer.frame(final), final, pause=(title, body))
            for _ in range(pause_frames):
                yield frame
        finally:
            renderer.close()

    dest.mkdir(exist_ok=True, parents=True)
    encode(output, frames(), fps=FPS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='task', required=True)
    photos = sub.add_parser('stereo', help='RGB + SGBM depth + LAS2-H depth + renderer truth photos')
    photos.add_argument('folder', type=Path, help='stereo bench folder with frames/sgbm/las2_h npz')
    photos.add_argument('dest', type=Path)
    photos.add_argument('--frame', type=int, default=0)
    view = sub.add_parser('view', help='pi-agent collage + left-eye still')
    view.add_argument('seed', type=Path, help='MCP seed folder with events.jsonl and PNGs')
    view.add_argument('dest', type=Path)
    init = sub.add_parser('initial', help='initial pinhole RGB-D with transparent hopper')
    init.add_argument('seed', type=Path, help='MCP seed folder with episode/initial.json and world.npz')
    init.add_argument('stereo_folder', type=Path, help='folder with las2_h_masked.npz for the initial pair')
    init.add_argument('dest', type=Path)
    run = sub.add_parser('run', help='pi-agent collage video with decision pauses')
    run.add_argument('seed', type=Path, help='MCP seed folder with branches/b018 and events.jsonl')
    run.add_argument('dest', type=Path)
    args = parser.parse_args()
    if args.task == 'stereo':
        stereo_photos(args.folder, args.dest, args.frame)
    elif args.task == 'initial':
        initial_hopper(args.seed, args.stereo_folder, args.dest)
    elif args.task == 'view':
        agent_view(args.seed, args.dest)
    else:
        agent_run(args.seed, args.dest)


if __name__ == '__main__':
    main()
