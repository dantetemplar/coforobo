"""LeRobot v2.1 AV1 colour and bit-exact RGB-packed millimetre MP4 tracks."""
import hashlib
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

GOP = 2
CRF = 30
PIX_FMT = 'yuv420p'
VIDEO_PATH = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'


def video_info(width: int, height: int, fps: int, depth: bool):
    return {'video.height':height,'video.width':width,'video.codec':'h264' if depth else 'av1',
            'video.pix_fmt':'gbrp' if depth else PIX_FMT,'video.is_depth_map':depth,'video.fps':fps,'video.channels':3,'has_audio':False}


class Encoder:
    def __init__(self,path: Path,shape,fps: int,depth: bool=False):
        self.depth = depth
        self.digest = hashlib.sha256()
        h,w,c = shape
        if c!=3 or w%2 or h%2 or min(w,h)<64:
            raise ValueError('AV1 yuv420p needs even RGB dimensions of at least 64 pixels')
        self.path = path
        self.shape = shape
        self.fps = fps
        self.count = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.container = av.open(str(self.path),'w',format='mp4')
        try:
            codec = 'libx264rgb' if self.depth else 'libsvtav1'
            options = ({'crf':'0','g':str(GOP),'preset':'fast','threads':'3','bf':'0'} if self.depth else
                       {'crf':str(CRF),'g':str(GOP),'preset':'8','svtav1-params':'lp=3'})
            self.stream = self.container.add_stream(codec,rate=self.fps,options=options)
            self.stream.codec_context.height,self.stream.codec_context.width = self.shape[:2]
            self.stream.codec_context.pix_fmt = 'bgr24' if self.depth else PIX_FMT
        except BaseException:
            self.container.close()
            raise
        return self

    def append(self,bgr):
        if bgr.shape!=self.shape or bgr.dtype!=np.uint8:
            raise ValueError('Unexpected AV1 input shape or dtype')
        bgr = np.ascontiguousarray(bgr)
        if self.depth:
            self.digest.update(bgr)
        frame = av.VideoFrame.from_ndarray(bgr,format='bgr24')
        frame.pts = self.count
        frame.time_base = Fraction(1,self.fps)
        self.container.mux(self.stream.encode(frame))
        self.count += 1

    def __exit__(self,typ,value,tb):
        try:
            if typ is None:
                self.container.mux(self.stream.encode())
        finally:
            self.container.close()
        if typ is None:
            check_track(self.path,self.count,self.fps,depth=self.depth)
            if self.depth:
                decoded = hashlib.sha256()
                with av.open(str(self.path)) as video:
                    for frame in video.decode(video=0):
                        decoded.update(np.ascontiguousarray(frame.to_ndarray(format='bgr24')))
                if decoded.digest()!=self.digest.digest():
                    raise ValueError(f'Lossless depth verification failed: {self.path}')


def check_track(path: Path, count: int, fps: int, *, depth: bool=False):
    """Verify actual packet PTS and sync samples, not just requested codec settings."""
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if (stream.codec_context.codec.canonical_name!=('h264' if depth else 'av1')
                or stream.codec_context.pix_fmt!=('gbrp' if depth else PIX_FMT)
                or stream.average_rate!=fps or stream.frames!=count or video.streams.audio):
            raise ValueError(f'Unexpected MP4 stream: {path}')
        packets = sorted((p.pts,p.is_keyframe) for p in video.demux(stream) if p.pts is not None)
        if len(packets)!=count or stream.time_base is None:
            raise ValueError(f'Incomplete video: {path}')
        last_key = -GOP
        for i,(pts,key) in enumerate(packets):
            if key:
                last_key = i
            if pts*stream.time_base*fps!=i or i-last_key>=GOP:
                raise ValueError(f'Invalid GOP or timestamp at frame {i}: {path}')


class Decoder:
    """Bounded frame cache with timestamp-checked seeking for shuffled samples."""
    def __init__(self,path: Path,fps: int,count: int):
        self.path,self.fps,self.count = path,fps,count
        self.cache: dict[int,np.ndarray] = {}

    def read(self,index: int) -> np.ndarray:
        if index not in self.cache:
            self.cache.clear()
            with av.open(str(self.path)) as video:
                stream = video.streams.video[0]
                stream.codec_context.thread_count = 2
                if stream.time_base is None or stream.frames!=self.count or stream.average_rate!=self.fps:
                    raise ValueError(f'Frame alignment mismatch: {self.path}')
                video.seek(int(Fraction(index,self.fps)/stream.time_base),stream=stream,backward=True)
                for frame in video.decode(stream):
                    if frame.pts is None:
                        raise ValueError('Missing presentation timestamp')
                    number = frame.pts*stream.time_base*self.fps
                    if number.denominator!=1:
                        raise ValueError('Off-grid presentation timestamp')
                    if number>=index:
                        self.cache[int(number)] = frame.to_ndarray(format='rgb24')
                    if len(self.cache)>=16:
                        break
            if index not in self.cache:
                raise ValueError(f'Missing frame {index}: {self.path}')
        return self.cache[index].copy()
