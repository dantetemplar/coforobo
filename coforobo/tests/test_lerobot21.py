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
        for key,codec,fmt in [(LEFT,'av1','yuv420p'),(DEPTH,'av1','yuv420p')]:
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
        self.assertEqual(rec.depth().dtype,np.uint16)
        self.assertEqual(rec.depth().shape,self.depth.shape)
        self.assertEqual(rec.actions.shape,(3,10,45))
        np.testing.assert_array_equal(rec.actions[1,:,0],np.arange(120,220,10))
        np.testing.assert_array_equal(rec.history[1,:,0],np.arange(25,125,10))
        np.testing.assert_array_equal(rec.history[0,:,0],[0]*8+[5,15])
        self.assertEqual(tab['target.valid'][2].as_py(),[1]+[0]*9)
        self.assertFalse((self.root/'coforobo').exists())
        self.assertEqual(rec.targets(1,servo=True)[0][0,0],139.)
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

    def test_ground_truth_stereo_and_training_profile(self):
        from coforobo.lerobot21 import SIM_DEPTH, policy_features
        from coforobo.perception.ground_truth import depth_mm
        mm = depth_mm(np.array([.123,84.256645,100.,0.,np.inf,np.nan]),100.)
        self.assertEqual(mm.dtype,np.uint16)
        np.testing.assert_array_equal(mm,[123,65535,0,0,0,0])
        depth = np.full_like(self.depth,500)
        depth[:,:,:32] = 0
        depth[:,:,64:] = 1500
        ok,jpeg = cv2.imencode('.jpg',np.full((64,192,3),123,'u1'))
        assert ok
        w = Writer(self.root)
        w.add(self.channels,self.command,[jpeg]*3,5,20,JOINTS,depth=depth,
              stereo_depth=True,depth_source='simulator')
        w.finish()
        full = Recording(self.root)
        self.assertEqual(full.depth_source,'simulator')
        self.assertEqual(full.stereo(0).shape,(2,64,96,3))
        np.testing.assert_allclose(full.depth(),depth,atol=40)
        self.assertFalse(full.depth()[:,:,:24].any())
        features = json.loads((self.root/'meta/info.json').read_text())['features']
        self.assertIn(DEPTH,features)
        self.assertNotIn(SIM_DEPTH,features)
        self.assertNotIn(SIM_DEPTH,policy_features(features))
        self.assertEqual(set(policy_features(features)),{LEFT,RIGHT,DEPTH,'observation.state','observation.state_hf'})
        sample = Episode(self.root).sample(0)[0]
        np.testing.assert_array_equal(sample['depth_valid'],full.depth_frame(0)>0)
        np.testing.assert_allclose(sample['depth'],full.depth_frame(0)/1000.)
        p = pq.ParquetFile(data_path(self.root)).metadata.row_group(0)
        for i in range(p.num_columns):
            column = p.column(i)
            self.assertEqual(column.compression,'ZSTD')
            if column.physical_type=='FLOAT':
                self.assertIn('BYTE_STREAM_SPLIT',column.encodings)

    def test_privileged_time_alignment(self):
        from coforobo.telemetry import privileged
        world = dict(qpos=np.zeros((201,67)),qvel=np.zeros((201,64)),depth=np.zeros((201,7)),
                     dose=np.arange(201)/201,grip_n=np.ones((201,3)),patch_n=np.ones((201,7)))
        for key in ('base_n','fork_n','pad_n','tamp_n'):
            world[key] = np.arange(201.)
        world['qpos'][:,[-11,-4]] = -1.
        domain = dict(seed=1,friction=[1]*3,pad_time=.005,gain=1.,com=[0]*3,light=1.,
                      tint=[1]*3,noise=0.,lag_ms=2,rgb_lag_ms=10)
        labels = privileged(world,domain,3)
        self.assertTrue(all(k.startswith('privileged.') for k in labels))
        self.assertFalse(labels['privileged.contact_force'][0].any())
        self.assertEqual(labels['privileged.contact_force'][1,-1,3],99.)
        self.assertTrue((labels['privileged.object_pose'][:,:,3]==1.).all())

    def test_invalid_source(self):
        w = Writer(self.root)
        with self.assertRaises(ValueError):
            w.add(self.channels,self.command,self.frames,0,20,JOINTS,depth=self.depth)
        self.assertFalse((self.root/'meta/info.json').exists())
