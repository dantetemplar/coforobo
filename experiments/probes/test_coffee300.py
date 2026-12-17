"""Quality gates, split isolation and pre-render storage tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pyarrow.parquet as pq

from coforobo.control.proprio import JOINTS
from coforobo.lerobot21 import CHANNELS, DEPTH, LEFT, RIGHT, Recording, Writer, data_path, decision_data, video_path
from experiments.probes.coffee300 import TARGET, validate_result
from experiments.probes.coffee_release import partition
from experiments.probes.warp_epa import FLAT_HASH, STOP_HASHES


class Coffee300Test(TestCase):
    def test_dense_trace_snapshots(self):
        from experiments.probes.coffee300 import TraceColumn
        values = TraceColumn()
        v = np.ones((3,3))
        values.append(v)
        v.fill(2.)
        values.append(v)
        values[-1][0] = 3.
        self.assertEqual(len(values),2)
        np.testing.assert_array_equal(values[0],np.ones((3,3)))
        np.testing.assert_array_equal(np.asarray(values)[1,0],[3.,3.,3.])
        np.testing.assert_array_equal(v,np.full((3,3),2.))
        numeric = TraceColumn()
        numeric.append(.75)
        numeric.append(2.)
        np.testing.assert_array_equal(np.array(numeric),[.75,2.])

    def test_packet_tape_has_no_aliases(self):
        from types import SimpleNamespace

        from experiments.probes.coffee300 import PacketTape
        packet = SimpleNamespace(**{k:np.full(s,.75) for k,s in CHANNELS.items()})
        desired = np.linspace(-1.,1.,45)
        tape = PacketTape(1)
        tape(packet,desired)
        desired.fill(0.)
        packet.q.fill(0.)
        self.assertEqual(len(tape),1)
        self.assertEqual(tape.desired[0,0],-1.)
        self.assertEqual(tape.channels['q'][0,0],.75)
        with self.assertRaises(ValueError):
            tape(packet,desired)

    def test_benchmark_rejects_partial_or_mismatched_waves(self):
        from experiments.probes.coffee300 import SEED_START
        from experiments.probes.coffee_compare import compare
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'waves').mkdir()
            rows = []
            for i in range(2):
                row = dict(seed=SEED_START+i,status='prefix_failed',reason='Interrupted dose')
                (root/f'case{i}.json').write_text(json.dumps(dict(row,wall_s=3.)))
                rows.append(row)
            wave = dict(seconds=4.,count=2,results=rows)
            (root/'waves/0.json').write_text(json.dumps(wave))
            with self.assertRaises(ValueError):
                compare(root,root,[0])
            result = compare(root,root,[0,1])
            self.assertEqual(result['native']['seconds'],6.)
            self.assertEqual(result['warp']['seconds'],4.)
            self.assertIsNone(result['native']['seconds_per_accepted'])
            self.assertEqual(result['native']['failures'],{'Interrupted dose':2})

    def test_seed_disjoint_release(self):
        rows = [dict(seed=i) for i in range(TARGET)]
        ordered,splits = partition(rows)
        self.assertEqual(splits,{'train':'0:240','val':'240:270','test':'270:300'})
        self.assertEqual(partition(rows[::-1])[0],ordered)
        with self.assertRaises(ValueError):
            partition(rows[:-1])
        with self.assertRaises(ValueError):
            partition(rows[:-1]+[rows[0]])

    def test_reject_physical_failures_and_unbalanced_mass(self):
        summary = dict(physical=True,samples=60000,peak_N=54.,grip_gaps_ms=0,palm_share=.85,
                       base_min_N=2.,max_offset_mm=.32)
        metrics = dict(summary,spill=0.,drift_mm=.1,bottom_min_last500_N=1.5,handle_max_N=0.,
                       tilt_end_deg=.3,yaw_deg=-10.,spread_after_mm=.1,spread_before_mm=1.)
        data: dict = dict(scope='bare-oracle-dataset',seed=10,domain=dict(seed=10,coffee='hybrid-2'),
                    drives='unitree_rl_lab/teacher_ff',params=dict(seat_support_mm=.6),samples=60000,
                    diagnosis=dict(summary,coffee_kg=dict(dispensed=.018,basket=.018,spilled=0.,airborne=0.)),
                    metrics=metrics,physics=dict(engine='mjlab',device='cuda:0',mujoco_warp='4.1.0',
                                              collision_gjk_sha256=STOP_HASHES['guarded'],collision_convex_sha256=FLAT_HASH))
        validate_result(data)
        for field,value in [('peak_N',49.),('grip_gaps_ms',1),('failure','Unexpected contact'),('physical',False)]:
            with self.assertRaises(ValueError):
                validate_result(dict(data,diagnosis=dict(data['diagnosis'],**{field:value})))
        data['diagnosis']['coffee_kg']['basket'] = .017
        with self.assertRaises(ValueError):
            validate_result(data)

    def test_prepared_and_direct_match(self):
        n = 221
        rgb = np.zeros((64,192,3),'u1')
        rgb[:,96:] = 120
        depth = np.full((64,96),600,'u2')
        values = {k:np.zeros((n,*shape),'f') for k,shape in CHANNELS.items()}
        desired = np.linspace(0,1,n*45,dtype='f').reshape(n,45)
        ticks = np.arange(20,n,100)
        columns,schema = decision_data(np.zeros((n,221),'f'),desired,ticks,5,0,0,JOINTS,servo=True)
        with TemporaryDirectory() as tmp:
            a,b = Path(tmp)/'direct',Path(tmp)/'prepared'
            writer = Writer(a)
            writer.add(values,desired,[rgb]*3,5,20,JOINTS,depth=np.stack([depth]*3),
                       depth_source='simulator',stereo_depth=True,servo=True)
            writer.finish()
            writer = Writer(b)
            writer.add_prepared(columns,schema,n,5,20,None,lambda i:(rgb,depth))
            writer.finish()
            self.assertTrue(pq.read_table(data_path(a)).equals(pq.read_table(data_path(b))))
            for k in (LEFT,RIGHT,DEPTH):
                self.assertEqual(video_path(a,k).read_bytes(),video_path(b,k).read_bytes())
            self.assertEqual(json.loads((a/'meta/info.json').read_text()),json.loads((b/'meta/info.json').read_text()))
            np.testing.assert_array_equal(Recording(a).actions,Recording(b).actions)
