"""LeRobot v2.1: causal camera rows, 1 kHz sidecar and lossless depth."""
import json
import tempfile
import unittest
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from coforobo.control.proprio import JOINTS
from coforobo.dataset import Episode, pack, unpack
from coforobo.lerobot21 import CHANNELS, DEPTH, LEFT, RIGHT, Recording, Writer, data_path, video_path


class LeRobot21(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/'dataset'
        self.command = np.arange(221,dtype='f')[:,None]*np.ones((1,45),'f')
        self.channels = {k:np.zeros((221,*shape),'f') for k,shape in CHANNELS.items()}
        self.channels['q'] = self.command
        self.depth = np.random.default_rng(42).integers(0,65536,(3,64,96),dtype='uint16')
        self.depth[0,0,0] = 0
        self.depth[1,2,2] = 65535
        ok,jpeg = cv2.imencode('.jpg',np.full((64,96,3),123,'u1'))
        assert ok
        self.frames = [jpeg]*3

    def test_index_stats_and_depth(self):
        w = Writer(self.root)
        for _ in range(2):
            w.add(self.channels,self.command,self.frames,5,20,JOINTS,depth=self.depth)
        w.finish()
        info = json.loads((self.root/'meta/info.json').read_text())
        self.assertEqual((info['codebase_version'],info['total_frames'],info['total_episodes']),('v2.1',6,2))
        self.assertEqual(info['fps'],10)
        tab = pq.read_table(data_path(self.root,1))
        self.assertEqual(set(tab.column_names),set(info['features'])-{LEFT,DEPTH})
        self.assertEqual(info['total_videos'],4)
        for key,codec,fmt in [(LEFT,'av1','yuv420p'),(DEPTH,'h264','gbrp')]:
            with av.open(str(video_path(self.root,key,1))) as track:
                stream = track.streams.video[0]
                self.assertEqual(stream.codec_context.codec.canonical_name,codec)
                self.assertEqual(stream.codec_context.pix_fmt,fmt)
                self.assertEqual(stream.frames,3)
        self.assertFalse({'qpos','qvel','grip_n','dose','ctrl'} & set(tab.column_names))
        self.assertEqual(tab['index'].to_pylist(),[3,4,5])
        self.assertEqual(tab['frame_index'].to_pylist(),[0,1,2])
        np.testing.assert_allclose(tab['timestamp'].to_numpy(),[0.,.1,.2])
        row = tab['observation.state'][1].as_py()
        self.assertEqual((row[0],row[-1],tab['action'][1].as_py()[0]),(115.,119.,120.))
        rec = Recording(self.root,1)
        np.testing.assert_array_equal(rec.depth(),self.depth)
        np.testing.assert_array_equal(rec.desired,self.command)
        stats = json.loads((self.root/'meta/episodes_stats.jsonl').read_text().splitlines()[1])['stats']
        self.assertEqual(stats['action']['count'],[3])
        self.assertEqual(stats['action']['mean'][0],120.)
        for key in (LEFT,DEPTH):
            self.assertEqual(np.shape(stats[key]['mean']),(3,1,1))
        with self.assertRaises(FileExistsError):
            Writer(self.root)

    def test_stereo_tail_and_history(self):
        rng = np.random.default_rng(42)
        jpeg = pack(rng.integers(0,256,(2,448,544,3),dtype='u1'),0.,rng)
        w = Writer(self.root)
        w.add(self.channels,self.command,[jpeg]*3,5,21,JOINTS)
        w.finish()
        ep = Episode(self.root)
        self.assertEqual(len(ep),2)  # frame captured at 200 arrives after the episode ends
        self.assertTrue(video_path(self.root,RIGHT).is_file())
        self.assertNotIn(RIGHT,pq.read_schema(data_path(self.root)).names)
        x,y,valid = ep.sample(1)
        self.assertEqual(x['rgb'].shape,unpack(jpeg).shape)
        # AV1 4:2:0 is lossy; the stereo eyes must retain their own luminance.
        for i,eye in enumerate(x['rgb']):
            expected = cv2.cvtColor(unpack(jpeg)[i],cv2.COLOR_RGB2GRAY)
            actual = cv2.cvtColor(eye,cv2.COLOR_RGB2GRAY)
            self.assertGreater(cv2.PSNR(expected,actual),24.)
        np.testing.assert_array_equal(x['sensors'][:,0],np.arange(26,117,10))
        self.assertEqual((x['previous'][0],y[0,0],valid.sum()),(120.,121.,5))

    def test_invalid_source(self):
        w = Writer(self.root)
        with self.assertRaises(ValueError):
            w.add(self.channels,self.command,self.frames,0,20,JOINTS,depth=self.depth)
        self.assertFalse((self.root/'meta/info.json').exists())
