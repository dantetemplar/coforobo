"""Local stdio MCP. Calls are serialized on the event-loop thread that owns the GL context."""
import json
import os
import secrets
import time
from pathlib import Path
from typing import Literal
from uuid import uuid4

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('COFOROBO_ROBOT', 'h2')

import cv2
import numpy as np
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, TextContent

from coforobo.paths import OUT

from .compute import calculate
from .episode import Episode
from .views import View

Action = Literal['move', 'shift', 'fingers', 'joints', 'hold', 'look']


class Lab:
    def __init__(self, path, budget=10):
        self.path, self.budget = path, budget
        self.episode = None
        self.number = 0
        self.calls = 0

    @property
    def state(self):
        e = self.episode
        if not e:
            return 'start'
        return f'{e.folder.name}:{e.tick}' + (':closed' if e.result else '')

    def log(self, **row):
        with (self.path/'events.jsonl').open('a') as out:
            print(json.dumps(dict(time_ns=time.time_ns(), state=self.state, **row), ensure_ascii=False), file=out)

    def call(self, tool, args):
        self.path.mkdir(exist_ok=True, parents=True)
        self.calls += 1
        call_id = f'{self.calls:05d}-{uuid4().hex[:12]}'
        self.log(call_id=call_id, tool=tool, request=args)
        error = False
        images = []
        try:
            info, images = self.dispatch(tool, **args)
        except ValueError as exc:
            error = True
            info = dict(error=str(exc))
        files = []
        content = []
        for i, rgb in enumerate(images):
            name = f'{call_id}-{i}.png'
            data = cv2.imencode('.png', rgb[:, :, ::-1])[1].tobytes()
            (self.path/name).write_bytes(data)
            files.append(name)
            content.append(Image(data=data, format='png').to_image_content())
        result = dict(call_id=call_id, state=self.state, attempts_left=self.budget-self.number, **info)
        if self.episode:
            result['calculations_left'] = self.episode.computations_left
        self.log(call_id=call_id, response=result, images=files)
        content.insert(0, TextContent(type='text', text=json.dumps(result, ensure_ascii=False)))
        return CallToolResult(content=content, structuredContent=result, isError=error)

    def dispatch(self, tool, state=None, **args):
        if state is not None and state != self.state:
            raise ValueError('Stale state, no action executed. Observe again.')
        e = self.episode
        if tool == 'reset':
            if self.number >= self.budget:
                raise ValueError('Attempt budget exhausted. Write report.')
            if args['mode'] == 'retry' and not e:
                raise ValueError('No previous scene')
            seed = e.seed if args['mode'] == 'retry' else secrets.randbits(32)
            self.close()
            self.number += 1
            self.episode = Episode(self.path/f'ep{self.number:03d}-{uuid4().hex[:8]}', seed)
            return self.episode.observe()
        if not e:
            raise ValueError('Call reset with state=start first.')
        if tool == 'observe':
            if e.result:
                return e.result, []
            return e.observe()
        if tool == 'report':
            if not e.result:
                raise ValueError('Finish episode before report')
            (self.path/'report.md').write_text(args['markdown'])
            return dict(saved=True), []
        if e.result:
            raise ValueError('Episode closed; reset or write report.')
        if tool == 'finish':
            return e.finish('finished', args['note']), []
        if tool == 'camera':
            e.view.configure(**args)
            return e.observe()
        if tool == 'compute':
            if not e.computations_left:
                raise ValueError('Calculation budget exhausted for this episode')
            e.computations_left -= 1
            info, _, rgb = e.observation()
            depth, valid = e.depth_arrays()
            return dict(stdout=calculate(args['code'], info, rgb, depth, valid)), []
        if tool == 'review':
            tick = args['tick']
            path = e.folder/'frames'/f'{tick:06d}.npz'
            if not path.is_file():
                raise ValueError('Use a recorded tick: multiples of 100 or action boundaries.')
            with np.load(path) as frame:
                images = [np.hstack(frame['rgb'])]
                if 'depth_m' in frame and 'depth_valid' in frame:
                    from .depth import visualize
                    images.append(visualize(frame['depth_m'], frame['depth_valid']))
                return dict(review_tick=tick, has_depth=len(images) > 1), images
        if tool not in ('act', 'preview'):
            raise ValueError('Unknown tool')
        block = e.hand.plan(args['kind'], args['duration_ms'], args['values'])
        if tool == 'preview':
            return e.preview(block)
        motion = e.act(block, args['stop_n'])
        observation, images = e.observe()
        return {**motion, **observation}, images

    def close(self):
        if self.episode:
            self.episode.close()
            self.episode = None


def make_server(lab):
    mcp = FastMCP('H2 pickup', log_level='WARNING', instructions=(
        'Paused H2 simulator. Start with reset(state="start"). Copy state from the last response; '
        'never issue parallel actions. No time passes outside act. Default: one synchronized 2x2 collage. '
        'Station axes +X forward, +Y left, +Z up. TCP is the centre between left fingertips. '
        'Forces in N ordered thumb, middle, index, palm; cells 7/7/7/12.'))

    @mcp.tool()
    async def reset(state: str, mode: Literal['new', 'retry'] = 'new') -> CallToolResult:
        """Use state='start' initially, then latest state. New random scene or retry same initial scene. Aborts unfinished episode."""
        return lab.call('reset', dict(state=state, mode=mode))

    @mcp.tool()
    async def observe() -> CallToolResult:
        """Current view (default: top/overview/side/end collage), left hand sensors and teacher-only pose.
        Basket centre in mm, local +X
        from handle end toward basket, +Z out of opening. Rotation maps object to station; angles ZYX deg."""
        return lab.call('observe', {})

    @mcp.tool()
    async def camera(view: View = 'collage', azimuth_deg: float | None = None, elevation_deg: float | None = None,
                     distance_mm: float | None = None, lookat_mm: list[float] | None = None,
                     axes: bool = True) -> CallToolResult:
        """Set persistent view without moving. collage (default): A top XY, B overview, C side Z, D fingers.
        stereo: raw head pair. depth: metric stereo depth colormap (black invalid). To orbit, choose top, oblique or side. Azimuth -360..360
        (0 looks along +X, 90 along +Y), elevation -90 overhead to 0 horizontal, range 160..1600 mm,
        aim [x,y,z] mm. Mat rulers: 10 mm ticks, absolute station labels. axes=false hides them."""
        return lab.call('camera', dict(view=view, azimuth_deg=azimuth_deg, elevation_deg=elevation_deg,
                                       distance_mm=distance_mm, lookat_mm=lookat_mm, axes=axes))

    @mcp.tool()
    async def compute(state: str, code: str) -> CallToolResult:
        """Run short Python on the current view, no simulation access. Use print (4 KiB). np, cv2, math,
        scipy (import), rgb (raw uint8 HWC), depth (float32 metres, NaN invalid), valid (bool mask), obs (dict).
        Collage: tiles['top'], tiles['overview'], tiles['side'], tiles['end']. Ps[i] maps station mm into that tile (or stereo eye), P=Ps[0].
        q=Ps[i]@[x,y,z,1]; uv=q[:2]/q[2].
        Stateless, no network. Six calls/episode, one thread, 3 CPU seconds and 1 GiB per call."""
        return lab.call('compute', dict(state=state, code=code))

    @mcp.tool()
    async def review(tick: int) -> CallToolResult:
        """Review stereo (and depth map when available) at a previous tick (ms, every 100 or action end). Does not rewind physics."""
        return lab.call('review', dict(tick=tick))

    @mcp.tool()
    async def preview(state: str, kind: Action, values: list[float], duration_ms: int) -> CallToolResult:
        """Same inputs as act. IK and proposed TCP (+) on each view in frame. No collision prediction or time advance."""
        return lab.call('preview', dict(state=state, kind=kind, values=values, duration_ms=duration_ms))

    @mcp.tool()
    async def act(state: str, kind: Action, values: list[float], duration_ms: int,
                  stop_n: float | None = None) -> CallToolResult:
        """One smooth movement, 1..4000 ms (30 s/episode). Station +X forward +Y left +Z up.
        move=[x_mm,y_mm,z_mm,yaw_deg] absolute left TCP overhand, joint interpolation, yaw from +X toward +Y.
        shift=[dx_mm,dy_mm,dz_mm] Cartesian relative to commanded TCP, same orientation, max 200 mm.
        fingers=[closure] 0 open .. 1 pinch. joints=[7 radians] thumb 3, middle 2, index 2.
        hold=[] advances physics. look=[pitch_deg] positive down (max 47.9). Optional stop_n stops at first
        finger or palm reaching threshold N. Force order thumb/middle/index/palm. Physical failure ends motion.
        """
        return lab.call('act', dict(state=state, kind=kind, values=values, duration_ms=duration_ms, stop_n=stop_n))

    @mcp.tool()
    async def finish(state: str, note: str) -> CallToolResult:
        """Close attempt and get independent score. Note observation, hypothesis and next experiment."""
        return lab.call('finish', dict(state=state, note=note))

    @mcp.tool()
    async def report(markdown: str) -> CallToolResult:
        """Save final strategy, trial evidence, failed hypotheses and simulator issues after finish."""
        return lab.call('report', dict(markdown=markdown))

    return mcp


def main():
    root = Path(os.environ.get('H2_RUN_DIR', OUT/'vlm'/uuid4().hex))
    lab = Lab(root, int(os.environ.get('H2_ATTEMPTS', '10')))
    try:
        make_server(lab).run(transport='stdio')
    finally:
        lab.close()


if __name__ == '__main__':
    main()
