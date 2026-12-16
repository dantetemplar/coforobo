"""CPU regression checks for the same shards and publication used on Modal."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pyarrow.parquet as pq

from coforobo.control.proprio import JOINTS
from coforobo.lerobot21 import (
    CHANNELS,
    DEPTH,
    DEPTH_ENCODING,
    LEFT,
    RIGHT,
    Recording,
    Writer,
    checksum,
    data_path,
    video_path,
)
from experiments.probes.student_dataset import discover, publish, validate
from experiments.student.split import split


class StudentDatasetTest(TestCase):
    def test_modal_snapshot(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/'physical'
            root = Path(tmp)/'training'
            for i in range(4):
                folder = src/'episodes'/f'ep{i}'
                folder.mkdir(parents=True)
                result = dict(seed=i,samples=210,domain=dict(rgb_lag_ms=20),diagnosis=dict(physical=i<3))
                (folder/'result.json').write_text(json.dumps(result))
                if i<3:
                    for name in ('world','packets'):
                        (folder/f'{name}.npz').touch()
            rows = discover(src)
            self.assertEqual([r['frames'] for r in rows],[2,2,2])
            parts = split(rows,[dict(r,status='cached') for r in rows])
            self.assertEqual([len(g) for g in parts.values()],[1,1,1])
            for r in rows[:2]:
                shard = root/'episodes'/r['episode']
                writer = Writer(shard)
                rgb = np.zeros((448,1216,3),'u1')
                rgb[:,608:] = 200
                writer.add({k:np.zeros((210,*shape),'f') for k,shape in CHANNELS.items()},
                           np.ones((210,45),'f'),[rgb]*2,5,20,JOINTS,depth=np.full((2,448,608),500,'u2'),
                           servo=True,stereo_depth=True,depth_source='simulator',source=r,
                           labels={'privileged.object_pose':np.zeros((2,2,7),'f')})
                writer.finish()
                receipt = dict(r,format='lerobot-v2.1',renderer='warp',sensor='cuda',depth_source='simulator',
                               decisions=2,source=r,rgb_encoding='av1-yuv420p-g2-crf30',depth_encoding=DEPTH_ENCODING,
                               data_sha256=checksum(shard))
                (shard/'info.json').write_text(json.dumps(receipt))
                with self.assertRaises(ValueError):
                    validate(shard,dict(r,result_sha256='changed'))
            report = publish(root,rows[:2])
            self.assertEqual(report,publish(root,rows[:2]))
            dest = Path(report['path'])
            self.assertFalse((dest/'coforobo').exists())
            self.assertEqual(report['frames'],4)
            table = pq.read_table(data_path(dest,1))
            self.assertEqual(table['index'].to_pylist(),[2,3])
            self.assertEqual(table['episode_index'].to_pylist(),[1,1])
            for key in (LEFT,RIGHT,DEPTH):
                self.assertEqual(video_path(shard,key).read_bytes(),video_path(dest,key,1).read_bytes())
            rec = Recording(dest,1)
            self.assertEqual(rec.history.shape,(2,10,221))
            self.assertEqual(rec.actions.shape,(2,10,45))
            self.assertGreater(rec.stereo(0)[1].mean(),190)
            self.assertEqual(rec.depth_frame(0).dtype,np.uint16)
            with self.assertRaises(ValueError):
                publish(root,[rows[0],rows[0]])
