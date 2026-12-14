"""Integrity and signal tests for the stable policy study."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.common.stable_protocol import cases, register
from experiments.stable.stable_sight import crop, features
from experiments.stable.stable_net import components, Field, LAGS, WIDTH, LATENT
from experiments.stable.stable_correction import align
from experiments.stable.train_stable_sight import compress


class StableChecks(unittest.TestCase):
    def test_causal_load_history(self):
        from experiments.bare.heel_observer import average
        x = np.arange(600,dtype=float)[:,None]
        at = np.array([500,550])
        for width in (20,150,500):
            target = np.stack([x[t-width:t].mean(0) for t in at])
            corrupted = x.copy()
            corrupted[550:] += 1.e8
            np.testing.assert_array_equal(average(corrupted,at,width),target)
        with self.assertRaises(ValueError):
            average(x,np.array([499]),500)

    def test_calibration_weight_floor(self):
        from experiments.grip.grip_calibration import importance
        seeds = np.array([3,5,5,5,5,8,8])
        w = importance(seeds,1)
        np.testing.assert_allclose([w[seeds==s].sum() for s in (3,5,8)],1./3.)
        w = importance(seeds,2)
        np.testing.assert_allclose([w[seeds==s].sum() for s in (3,5,8)],[.2,.4,.4])
        with self.assertRaises(ValueError):
            importance(seeds,0)

    def test_lateral_readout_diagnostic(self):
        from experiments.grip.entry_readout import decode
        rng = np.random.default_rng(180)
        mapping = rng.normal(size=(3,7))
        mapping[2] = 0.
        xy = rng.normal(size=(5,2))
        np.testing.assert_allclose(decode(xy @ mapping[:2],mapping),xy,atol=1.e-12)
        with self.assertRaises(ValueError):
            decode(xy @ mapping[:2],np.zeros_like(mapping))

    def test_proximal_load_interval(self):
        from experiments.grip.refined_proof import coverage
        touch = np.zeros((4,2,33))
        normal = np.zeros((4,3))
        normal[:,1] = [1.,1.,1.,.51]
        touch[1,1,7] = .7
        touch[2,1,11] = .8
        touch[3,1,7] = .4
        self.assertEqual(coverage(touch,normal),(1,[2,3]))
        touch[1,1,11] = .4
        with self.assertRaises(ValueError):
            coverage(touch,normal)

    def test_registration(self):
        seq = cases('f'*64)
        self.assertEqual(list(map(len,seq)), [20,20])
        self.assertEqual(len(set(sum(seq,[]))),40)
        self.assertGreaterEqual(min(sum(seq,[])),1300000000)
        self.assertNotEqual(seq,cases('0'*64))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'trial'
            register(folder, [__file__])
            with self.assertRaises(FileExistsError):
                register(folder, [__file__])

    def test_binocular_signal(self):
        rgb = np.zeros((2,448,544,3),np.uint8)
        x = crop(rgb)
        self.assertEqual(x.shape,(2,144,176,3))
        with self.assertRaises(ValueError):
            crop(rgb[0])
        z = np.zeros((1,3,2,10,12,16),'f')
        for k, (y,u) in enumerate(((95,110),(50,40),(80,140))):
            a = features(x[None],z,k)[0]
            for i in range(2):
                other = x.copy()
                other[i,y,u-15*i] = 100
                b = features(other[None],z,k)[0]
                self.assertEqual(np.count_nonzero(a-b),1)

    def test_train_only(self):
        x = np.random.default_rng(42).normal(size=(120,12))
        code, basis = compress(x,100,3)
        x[100:] = 1e5
        new, matrix = compress(x,100,3)
        np.testing.assert_array_equal(code[:100],new[:100])
        np.testing.assert_array_equal(matrix,basis)
        np.testing.assert_allclose(np.cov(code[:100].T,bias=True),np.eye(3),atol=1e-10)

    def test_offline_match(self):
        y = np.linspace(0,1,450)[:,None]*np.ones((1,21))
        self.assertEqual(align(y[:151:10],y),150)
        self.assertIsNone(align(y[:151:10],np.zeros_like(y)))
        self.assertIsNone(align(y[:151:10]+.5,y))

    def test_history_only(self):
        import torch
        torch.set_num_threads(1)
        x = torch.randn(4,len(LAGS),WIDTH)
        model = Field().eval()
        with torch.no_grad():
            y = model(x)
            self.assertEqual(y.shape,(4,LATENT))
            torch.testing.assert_close(y[1],model(x[1:2])[0])

    def test_delay_is_observation_conditioned(self):
        import torch
        from experiments.stable.machine_train import BOUNDARY, delayed_histories, augment
        from experiments.stable.stable_net import STRIDE
        x = torch.arange(282).reshape(1,-1,1).float()
        lag = torch.tensor(LAGS)
        center = BOUNDARY*STRIDE
        k = torch.tensor([BOUNDARY,BOUNDARY+1])
        past = delayed_histories(x,torch.tensor([0,0]),k,torch.tensor([5,5]),lag)
        self.assertEqual(past[0,-1].item(),center)
        self.assertEqual(past[1,-1].item(),center+STRIDE)
        self.assertTrue((past[0,-5:]==center).all())
        states, target, vision = augment(x,torch.arange(94),94,torch.tensor([[[1.],[-1.]]]),lag)
        torch.testing.assert_close(states[-96:-48],states[-48:])
        self.assertTrue((vision[-96:-48]!=vision[-48:]).all())
        self.assertTrue((target[-96:-48]!=target[-48:]).all())

    def test_settling(self):
        import torch
        from experiments.stable.machine_train import BOUNDARY, delayed_histories
        x = torch.zeros(1,282,249)
        settle = torch.arange(5)[:,None].expand(5,221)
        result = delayed_histories(x,torch.tensor([0]),torch.tensor([BOUNDARY]),
                                   torch.tensor([2]),torch.tensor([9,6,3,2,1,0]),settle)
        self.assertEqual(result[0,:,1].tolist(),[0,0,3,4,4,4])
        self.assertEqual(result[:,:,221:].count_nonzero(),0)

    def test_bimanual(self):
        import torch
        from experiments.stable.late_net import context, BothHands, BOTH
        sample = np.zeros((2,7))
        sample[1,6] = .25
        feature = context(sample,5)
        self.assertEqual(feature.shape,(2,85))
        self.assertFalse(np.array_equal(feature[0],feature[1]))
        net = BothHands().eval()
        x = torch.randn(4,len(LAGS),221+len(BOTH))
        net.calibrate(x.flatten(0,1))
        self.assertEqual(len(BOTH),28)
        self.assertEqual(net(x,torch.zeros(4,8)).shape,(4,LATENT))

    def test_full_layout(self):
        import torch
        from experiments.stable.late_net import BothHands, FULL, JOINTS
        self.assertEqual(len(FULL),29)
        self.assertEqual(JOINTS.tolist(),[14,*range(17,45)])
        self.assertEqual(FULL[0],14)
        self.assertEqual(FULL[-7:].tolist(),[38,39,40,43,44,41,42])
        x = torch.randn(4,len(LAGS),221+len(FULL))
        net = BothHands(trunk=True).eval()
        net.calibrate(x.flatten(0,1))
        net.load_state_dict(net.state_dict())
        self.assertEqual(net(x,torch.zeros(4,8)).shape,(4,LATENT))

    def test_wrist_feedback(self):
        import torch
        from experiments.bare.heel_net import Wrist,Servo,channels
        from experiments.common.proprio import Packet
        q = np.zeros(45)
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        touch = np.ones((2,33))
        packet = Packet(q,q,q,imu,touch)
        np.testing.assert_array_equal(channels(q,q,touch[0])[-3:],[7,7,7])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            model = Wrist()
            with torch.no_grad():
                model.feedback[-1].bias.fill_(6.)
            torch.save(dict(model=model.state_dict(),direction=torch.ones(7)),path)
            servo = Servo(path)
            u = np.stack([servo.correct(q,packet) for _ in range(50)])
            self.assertTrue(np.all(u[:,17:24]>0))
            self.assertTrue(np.all(abs(np.diff(u,axis=0))<=.00005001))
            self.assertEqual(np.count_nonzero(u[:,:17])+np.count_nonzero(u[:,24:]),0)
            self.assertEqual(np.count_nonzero(q),0)

    def test_vector_feedback(self):
        import torch
        from experiments.common.support_net import Adjust,Support
        from experiments.common.proprio import Packet
        q = np.zeros(45)
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        packet = Packet(q,q,q,imu,np.ones((2,33)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            model = Adjust()
            with torch.no_grad():
                model.feedback[-1].weight.zero_()
                model.feedback[-1].bias.copy_(torch.arange(7)-3.)
            torch.save(dict(model=model.state_dict(),layout='vector'),path)
            servo = Support(path)
            commands = np.stack([servo.correct(q,packet) for _ in range(100)])
            self.assertGreater(commands[-1,23],0.)
            self.assertLess(commands[-1,17],0.)
            self.assertEqual(np.count_nonzero(commands[:,:17])+np.count_nonzero(commands[:,24:]),0)
            self.assertLessEqual(abs(np.diff(commands,axis=0)).max(),.00005001)
            self.assertEqual(np.count_nonzero(q),0)

    def test_pressure_context(self):
        import torch
        from experiments.common.compress_net import PressAdjustment, Hand, channels
        from experiments.common.proprio import Packet
        q = np.zeros(45)
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        touch = np.ones((2,33))
        packet = Packet(q,q,q,imu,touch)
        signal = channels(q,q,touch)
        self.assertEqual(len(signal),63)
        np.testing.assert_array_equal(signal[-7:],[7]*6+[12])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'hand.pt'
            model = PressAdjustment()
            with torch.no_grad():
                model.net[-1].weight.zero_()
                model.net[-1].bias.copy_(torch.arange(14)-6.)
            torch.save(dict(model=model.state_dict()),path)
            hand = Hand(path)
            y = np.stack([hand.correct(q,packet) for _ in range(120)])
            self.assertEqual(np.count_nonzero(y[:,:31]),0)
            self.assertLess(y[-1,31],0.)
            self.assertGreater(y[-1,44],0.)
            self.assertLessEqual(abs(np.diff(y,axis=0)).max(),.00014001)
            self.assertEqual(np.count_nonzero(q),0)

    def test_disjoint_corrections(self):
        from experiments.feedback.audit_hands import combine
        class Servo:
            def __init__(self,value):
                self.value = value

            def correct(self,base,packet):
                return base+self.value*packet
        original = np.zeros(45)
        result = combine(original,1.,Servo(.001),Servo(-.002))
        self.assertEqual(np.count_nonzero(result),16)
        np.testing.assert_array_equal(result[17:24],.001)
        np.testing.assert_array_equal(result[31:38],-.002)
        np.testing.assert_array_equal(result[[39,42]],-.002)
        self.assertFalse(original.any())

    def test_pressure_spatial_information(self):
        import torch
        from experiments.common.compress_net import channels
        from experiments.grip.fine_features import fine, FinePress
        q = np.zeros(45)
        a = np.zeros((2,33))
        a[0,5] = 4.
        b = np.zeros_like(a)
        b[0,6] = 4.
        np.testing.assert_array_equal(channels(q,q,a),channels(q,q,b))
        self.assertFalse(np.array_equal(fine(q,q,a),fine(q,q,b)))
        values = fine(np.stack([q,q]),np.stack([q,q]),np.stack([a,b]))
        self.assertEqual(values.shape,(2,129))
        x = torch.zeros(2,280)
        x[:,22:151] = torch.tensor(values)
        self.assertEqual(FinePress()(x)[1].shape,(2,14))

    def test_angular_coupling(self):
        import torch
        from experiments.grip.pair_feedback import Coupling,sensations
        from experiments.common.proprio import Packet
        q = np.arange(45,dtype=float)*.01
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        packet = Packet(q,q,q,imu,np.zeros((2,33)))
        sample = sensations(packet)
        self.assertEqual(len(sample),94)
        np.testing.assert_array_equal(sample[:14],q[31:])
        net = Coupling().eval()
        batch = torch.tensor(np.r_[np.zeros(12),sample,sample,sample],dtype=torch.float32)
        with torch.no_grad():
            self.assertEqual(net(batch).shape,(7,))
            torch.testing.assert_close(net(batch),net(batch.repeat(2,1))[0])

    def test_offline_tangent_labels(self):
        import torch
        from experiments.grip.elastic_labels import augment
        x = torch.zeros(16,280)
        y = torch.zeros(16,14)
        unit = torch.eye(7,4).repeat(16,3,1)
        expanded, labels = augment(x,y,unit,.5)
        self.assertFalse(x.any() or y.any())
        self.assertTrue(expanded[:8].any())
        self.assertFalse(expanded[8:].any() or labels[8:].any())
        torch.testing.assert_close(expanded[:,22:36],expanded[:,151:165])
        torch.testing.assert_close(labels[:,:7],500.*(expanded[:,22:29]-expanded[:,29:36]))
        self.assertFalse(expanded[:,:22].any() or labels[:,7:].any())

    def test_grasp_history_is_causal(self):
        from experiments.grip.grip_history_probe import history,LAGS,predict
        rng = np.random.default_rng(42)
        q = rng.normal(size=(4100,45))
        tau = rng.normal(size=q.shape)
        touch = rng.random(size=(4100,2,33))
        at = np.arange(3900,4001,10)
        x = history(q,tau,touch,at)
        self.assertEqual(x.shape,(len(at),len(LAGS),2,47))
        for a in (q,tau,touch):
            a[4000:] = 1.e6
        np.testing.assert_array_equal(x,history(q,tau,touch,at))
        np.testing.assert_allclose(x[-1,0,1,:7],q[3950:4000,38:].mean(0))
        with self.assertRaises(ValueError):
            history(q,tau,touch,[100])
        labels = rng.normal(size=(len(x),2,3))
        train = at<3970
        estimate = predict(x,labels,train,'fused_history')
        labels[~train] = 1.e7
        np.testing.assert_array_equal(estimate,predict(x,labels,train,'fused_history'))

    def test_delayed_taxels(self):
        from experiments.grip.tactile_memory import TactileBuffer,offline,memory_features,WIDTH
        from experiments.grip.train_compress import sensors
        t = np.random.default_rng(77).uniform(0,20,size=(5200,2,33))
        q = np.zeros((len(t),45))
        expected = offline(t)
        z = sensors(dict(q=q,tau=q,touch=t),encoder=memory_features)
        # sensors() excludes the separate 22 nominal joint channels.
        self.assertEqual(z.shape,(len(t),258+WIDTH))
        np.testing.assert_array_equal(expected,z[:,258:])
        stream = TactileBuffer()
        for i,sample in enumerate(t[:-1]):
            stream.append(sample)
            if i==3013:
                new = TactileBuffer()
                new.restore(stream.values,stream.offset)
                stream = new
            if i%31==0:
                np.testing.assert_allclose(stream.features(),expected[i+1],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(expected[-1,:66],t[-351:-301].mean(0).ravel(),atol=1.e-10,rtol=0.)

    def test_landing_diagnostic_extension(self):
        from experiments.grip.landing_pair import drive,metrics
        def prior(t):
            return np.asarray(t)[...,None]*np.ones(7)*.0001
        commands = np.zeros((311,45))
        commands[:,17:24] = prior(np.arange(311))+.0002
        commands[:,32] = 1.
        full = drive(commands,prior,0)
        np.testing.assert_array_equal(full[:311],commands)
        np.testing.assert_allclose(full[:,17:24],prior(np.arange(2400))+.0002)
        np.testing.assert_array_equal(full[:,32],1.)
        commands[3,17] += .02
        with self.assertRaises(ValueError):
            drive(commands,prior,0)
        q = np.zeros((2400,67))
        q[:,[56,59]] = [np.cos(np.radians(-27.5)),np.sin(np.radians(-27.5))]
        w = dict(qpos=q,base_n=np.ones(2400),heel_n=np.ones(2400),grip_n=np.ones((2400,3)))
        self.assertTrue(metrics(w,None,311)['stable'])
        w['heel_n'][-500] = 0.
        self.assertFalse(metrics(w,None,311)['stable'])
        w['heel_n'][-500] = 1.
        w['grip_n'][20,1] = 0.
        self.assertFalse(metrics(w,None,311)['stable'])

    def test_radial_range(self):
        import torch
        from experiments.grip.radial_limit import radial
        raw = torch.tensor([[2.,-6.,4.],[1.,2.,-3.],[0.,0.,0.]])
        bounded = radial(raw,3.)
        torch.testing.assert_close(bounded[0],.5*raw[0])
        torch.testing.assert_close(bounded[1:],raw[1:])

    def test_hand_stream_matches_supervision(self):
        import torch
        from experiments.common.compress_net import Hand,NOMINAL
        from experiments.grip.fine_features import FinePress,fine
        from experiments.grip.tactile_memory import MemoryPress,LAGS,memory_features
        from experiments.common.proprio import Packet
        from experiments.grip.train_compress import sensors
        rng = np.random.default_rng(991)
        n = 2782
        log = dict(q=rng.normal(size=(n,45)),tau=rng.normal(size=(n,45)),touch=rng.random((n,2,33)))
        nominal = rng.normal(size=(n,45))
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'hand.pt'
            for network,features,memory in [(FinePress,fine,False),(MemoryPress,memory_features,True)]:
                state = dict(model=network().state_dict(),taxels=True)
                if memory:
                    state['memory_ms'] = list(LAGS)
                torch.save(state,path)
                policy = Hand(path)
                inputs = []
                policy.model.register_forward_pre_hook(lambda module,args: inputs.append(args[0].numpy().copy()))
                for i in range(1,n):
                    packet = Packet(imu=imu,dq=np.zeros(45),**{k:v[i-1] for k,v in log.items()})
                    policy.correct(nominal[i],packet)
                expected = np.column_stack([nominal[:,NOMINAL],sensors(log,encoder=features)])
                np.testing.assert_allclose(inputs,expected[1::10],rtol=2.e-7,atol=2.e-7)
            state['memory_ms'] = [1,2,3,4]
            torch.save(state,path)
            with self.assertRaises(ValueError):
                Hand(path)

    def test_offline_deflection(self):
        from experiments.grip.deflection_labels import compensation
        from experiments.grip.unload_probe import alignment
        terms = np.zeros((4,6,3))
        terms[:,0,:] = [.15,-.25,1.]
        terms[:,1,:] = [.05,-.10,.4]
        terms[0,2,:] = [.10,-.15,.6]
        terms[2,0,0] = 4.
        terms[3,0,2] = 50.
        result = compensation(terms)
        np.testing.assert_allclose(result[0],0.,atol=1.e-12)
        np.testing.assert_allclose(result[1],[-.10,.15])
        np.testing.assert_array_equal(result[3],result[1])
        self.assertAlmostEqual(np.linalg.norm(result[2]),.65)
        report = dict(prior=3000,autonomous=False,failure=None,
                      stages=dict(press=45172,unload=48200,rejoin=52002))
        at = alignment(report)
        self.assertEqual(len(at),6900)
        np.testing.assert_array_equal(at[[0,3049,3050,-1]],[3000,6027,6028,9829])
        self.assertTrue((np.diff(at)>=0).all())

    def test_release_alignment(self):
        from experiments.tamping.release_examples import align
        for delay in (0,1600):
            at = align(3223+delay,3900-delay,delay)
            self.assertEqual(len(at),3850-delay)
            self.assertEqual(at[0],3223+delay)
            self.assertEqual(at[-1],3223+3900-1)
            self.assertTrue((np.diff(at)>=0).all())
        for args in [(3223,300,0),(3223,3000,1600),(3050,3000,0)]:
            with self.assertRaises(ValueError):
                align(*args)

    def test_right_taxels_only(self):
        from experiments.feedback.touch_exchange import exchange,START,STOP
        from experiments.common.proprio import Packet
        q = np.zeros(45)
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        original = Packet(q,q,q,imu,np.ones((2,33)))
        donor = np.arange(33*(STOP-START),dtype=float).reshape(-1,33)
        for lag in (14,23):
            first = START+lag-1
            end = STOP+lag-1
            for i in (0,first-1,end,end+1):
                self.assertIs(exchange(original,i,lag,donor,'exchange'),original)
            for i in (first,first+1,end-1):
                self.assertIs(exchange(original,i,lag,donor,'sham'),original)
                replaced = exchange(original,i,lag,donor,'exchange')
                for key in ('q','dq','tau','imu'):
                    self.assertIs(getattr(replaced,key),getattr(original,key))
                np.testing.assert_array_equal(replaced.touch[0],original.touch[0])
                np.testing.assert_array_equal(replaced.touch[1],donor[i-first])
        np.testing.assert_array_equal(original.touch,1.)

    def test_exchange_receipt_window(self):
        from experiments.feedback.check_touch_exchange import expected_inputs
        from experiments.feedback.touch_exchange import START,STOP
        first = START+23
        signals = np.zeros((first+STOP-START+10,2,33),dtype='f')
        donor = np.ones((STOP-START,33),dtype='f')
        actual = expected_inputs(signals,donor,first,'exchange')
        self.assertEqual(len(actual),len(signals)-1)
        changed = np.flatnonzero(actual[:,0])
        np.testing.assert_array_equal(changed,np.arange(first-1,first-1+len(donor)))
        np.testing.assert_array_equal(expected_inputs(signals[:first+230],donor,first,'exchange'),
                                      actual[:first+229])
        self.assertFalse(expected_inputs(signals,donor,first,'sham').any())
        self.assertFalse(signals.any())

    def test_pregrip_training_window(self):
        from experiments.grip.grip_variants import envelope
        t = np.arange(39950,45150)
        gain = envelope(t)
        self.assertTrue(np.all((gain>=0.)&(gain<=1.)))
        np.testing.assert_array_equal(gain[t<=40100],0.)
        np.testing.assert_array_equal(gain[(t>=40850)&(t<=41500)],1.)
        np.testing.assert_array_equal(gain[t>=42100],0.)
        self.assertLess(float(abs(np.diff(gain)).max()),.003)

    def test_projection_limits_only(self):
        from experiments.grip.bounded_targets import constrain
        base = np.zeros((3,22))
        base[:,8:15] = [-.67,.02,.84,.48,-1.23,.12,-.10]
        raw = np.zeros((3,14))
        raw[0] = np.arange(14)
        raw[1,6],raw[2,6] = 62.,-55.
        raw[2,10] = 50.
        proposed,report = constrain(base,raw)
        self.assertEqual(report['rows'],2)
        np.testing.assert_array_equal(proposed[0],raw[0])
        np.testing.assert_array_equal(proposed[:,7:],raw[:,7:].clip(-40.,40.))
        self.assertLessEqual(abs(proposed).max(),40.)
        before,after = report['clip_project_p95_mm']
        self.assertLess(after,before)
        self.assertEqual(raw[1,6],62.)

    def test_sham_ulp_diagnostics(self):
        from experiments.feedback.sham_sensitivity import onset
        original = np.ones((5,3))
        changed = original.copy()
        changed[2,0] = np.nextafter(1.,2.)
        changed[3,1] += .001
        row = onset(original,changed)
        self.assertEqual(row['first'],2)
        self.assertEqual(row['initial'],np.finfo(float).eps)
        self.assertEqual(row['over_one_micro'],3)
        self.assertIsNone(onset(original,changed[:2])['first'])

    def test_approach_pulse_pair(self):
        from experiments.feedback.approach_stress import START,WIDTH,LENGTH,wrench,assess,KEYS
        base = {k:np.zeros((LENGTH,3)) for k in (*KEYS,'touch')}
        base.update(qpos=np.zeros((LENGTH,67)),desired=np.zeros((LENGTH,45)),nominal=np.zeros((LENGTH,45)),
                    tool_forces=np.zeros((LENGTH,3,3)),force_y=np.zeros(LENGTH))
        base['qpos'][:,56] = 1.
        trial = {k:v.copy() for k,v in base.items()}
        trial['force_y'][:] = [wrench(i,-1) for i in range(LENGTH)]
        self.assertAlmostEqual(trial['force_y'].sum()/1000.,-.03)
        self.assertEqual(np.count_nonzero(trial['force_y']),WIDTH)
        trial['qpos'][START+1:,61] = -.00012
        row = assess(trial,base,-1,True,None)
        self.assertAlmostEqual(row['residual_500_ms_mm'],.12)
        trial['desired'][START+5,31] = .00001
        with self.assertRaises(ValueError):
            assess(trial,base,-1,True,None)
        self.assertEqual(assess(trial,base,-1,False,None)['change_ms'],5)
        trial['qpos'][START-1,61] = .0001
        with self.assertRaises(AssertionError):
            assess(trial,base,-1,False,None)

    def test_physical_readout_step(self):
        from experiments.common.physical_readout import update,PROBES,reward,LENGTH
        matrix = np.array([[.76,.11],[-.05,.81]])
        initial = np.array([-.31,.17])
        response = PROBES @ matrix.T+initial
        jac,step = update(response)
        np.testing.assert_allclose(jac,matrix)
        self.assertLess(np.linalg.norm(jac @ step+initial),.10)
        self.assertLessEqual(np.linalg.norm(update(response+5.)[1]),.420000001)
        with self.assertRaises(ValueError):
            update(response[:3])
        w = dict(qpos=np.zeros((LENGTH,67)),grip_n=np.ones((LENGTH,3)),
                 right_n=np.ones((LENGTH,3)),palm_n=np.zeros(LENGTH),park_n=np.zeros(LENGTH),
                 heel_n=np.ones(LENGTH),base_n=np.ones(LENGTH))
        w['qpos'][:,56] = 1.
        w['qpos'][:,60] = .0002
        score,point = reward(w,None)
        self.assertAlmostEqual(score,-.04)
        np.testing.assert_allclose(point,[.2,0.])
        w['qpos'][:,62] = .010
        self.assertIsNone(reward(w,None)[1])
        self.assertIsNone(reward(w,'failed')[1])

    def test_bounded_readout_update(self):
        import copy
        from experiments.grip.fine_features import FinePress
        from experiments.grip.check_physical_readout import changed_rows
        base = dict(model=FinePress().state_dict(),taxels=True)
        changed = copy.deepcopy(base)
        changed['model']['net.4.bias'][0] += .2
        self.assertEqual(changed_rows(base,changed),1)
        changed['model']['net.4.weight'][7,0] += .15
        with self.assertRaises(AssertionError):
            changed_rows(base,changed)

    def test_exit_reward(self):
        from experiments.grip.exit_search import HORIZON,evaluate,proposal,extend
        q = np.zeros((HORIZON,67))
        q[:,[56,63]] = 1.
        q[:,62] = np.linspace(-.011,.003,HORIZON)
        loads = np.zeros((HORIZON,3,3))
        loads[:600,2,2] = 20.
        w = dict(qpos=q,grip_n=np.ones((HORIZON,3)),right_n=np.ones((HORIZON,3)),
                 base_n=np.ones(HORIZON),heel_n=np.ones(HORIZON),tool_forces=loads,
                 palm_n=np.zeros(HORIZON),park_n=np.zeros(HORIZON))
        reference = evaluate(w,None)
        self.assertTrue(reference['cleared'])
        self.assertFalse(evaluate(w,'physical refusal')['cleared'])
        w['heel_n'][311] = 0.
        self.assertFalse(evaluate(w,None)['cleared'])
        w['heel_n'][311] = 1.
        q[100,60] = .00051
        self.assertFalse(evaluate(w,None)['cleared'])
        q[:,60] = 0.
        q[:,62] = -.011
        self.assertLess(evaluate(w,None)['reward'],reference['reward'])
        np.testing.assert_allclose(proposal(np.ones(5)),0.,atol=1.e-12)
        self.assertGreater(proposal([0.,1.,0.,0.,0.])[0],0.)
        original = np.zeros((117,45))
        original[-1,33] = .001
        extended = extend(original,100,np.zeros((200,14)))
        np.testing.assert_array_equal(extended[:117],original)
        np.testing.assert_array_equal(extended[117],original[-1])
        self.assertEqual(len(extended),300)

    def test_exit_improvement_needs_clearance(self):
        from experiments.grip.exit_search import HORIZON
        from experiments.grip.fit_exit_search import improvement
        failure = dict(cleared=False,failure='rim',reward=-2.,samples=900,move=[0.,0.])
        good = dict(cleared=True,failure=None,reward=.86,samples=HORIZON,move=[.18,0.])
        better = dict(good,reward=.93,move=[0.,-.18])
        np.testing.assert_array_equal(improvement([]),[0.,0.])
        np.testing.assert_array_equal(improvement([failure]),[0.,0.])
        np.testing.assert_array_equal(improvement([failure,good,better]),better['move'])
        np.testing.assert_array_equal(improvement([good,better]),[0.,0.])
        np.testing.assert_array_equal(improvement([failure,dict(good,samples=900)]),[0.,0.])

    def test_fixed_readout_contrast(self):
        import torch
        from experiments.grip.readout_contrast import intervals,issued
        from experiments.grip.fine_features import FinePress,fine
        from experiments.common.compress_net import Hand
        from experiments.common.proprio import Packet
        from experiments.grip.train_compress import sensors
        for n in (200,46390,50021,61000):
            windows = dict(intervals(n,25))
            indices = np.concatenate([np.arange(s.start,s.stop) for s in windows.values()])
            np.testing.assert_array_equal(indices,np.arange(n))
        self.assertNotIn('return',dict(intervals(51123,20)))
        rng = np.random.default_rng(128)
        q = rng.normal(size=(500,45))
        tau = rng.normal(size=q.shape)
        touch = rng.random((len(q),2,33))
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'hand.pt'
            torch.save(dict(model=FinePress().state_dict(),taxels=True),path)
            hand = Hand(path)
            predictions = issued(hand.model,sensors(dict(q=q,tau=tau,touch=touch),encoder=fine),q)
            expected = q[:,31:].copy()
            for i in range(1,len(q)):
                packet = Packet(q[i-1],q[i-1],tau[i-1],imu,touch[i-1])
                expected[i] = hand.correct(q[i],packet)[31:]
            np.testing.assert_allclose(predictions,expected,rtol=0.,atol=1.e-9)

    def test_separate_hand_regressors(self):
        from experiments.grip.grasp_delta import weights,predict,LAGS
        rng = np.random.default_rng(77)
        seeds = np.array([4,4,4,5,6,7,8,9])
        w = weights(seeds)
        self.assertAlmostEqual(w.sum(),6.)
        self.assertAlmostEqual(w[seeds==4].sum(),1.)
        train = seeds<8
        x = rng.normal(size=(len(seeds),2,len(LAGS),47))
        y = rng.normal(size=(len(seeds),2,3))
        first = predict(x,y,seeds,train,'fusion_history')
        x[:,0] += 5.
        y[~train] = 10000.
        second = predict(x,y,seeds,train,'fusion_history')
        np.testing.assert_array_equal(first[:,1],second[:,1])
        with self.assertRaises(ValueError):
            predict(x,y,seeds,np.arange(len(y))<2,'skin')

    def test_compiled_angular_feedback(self):
        from experiments.grip.train_grasp_motor import compile_head
        from experiments.grip.grasp_motor import angular
        from experiments.grip.grasp_delta import predict
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(832)
        seeds = np.arange(30)//2
        train = seeds<12
        x = rng.normal(size=(30,2,47))
        y = rng.normal(size=(30,2,3))
        pos = rng.normal(size=(30,2,3))
        frames = Rotation.random(60,random_state=rng).as_matrix().reshape(30,2,3,3)
        mapping = rng.normal(size=(3,7))
        for kind in ('fusion','skin'):
            params = compile_head(x[train],y[train],seeds[train],mapping,kind)
            pred = predict(x[:,:,None],y,seeds,train,kind)
            points = pos+np.einsum('nhij,nhj->nhi',frames,pred)
            out = angular(pos,frames,x,*params)
            np.testing.assert_allclose(out,(points[:,1]-points[:,0]) @ mapping,atol=1.e-10)
            np.testing.assert_allclose(angular(pos[-1],frames[-1],x[-1],*params),out[-1],atol=1.e-10)
        with self.assertRaises(ValueError):
            compile_head(x,y,seeds+10**9,mapping,'fusion')

    def test_mesh_bounds_conservative(self):
        from experiments.common.dense_clearance import bounds,placement
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(815)
        vertices = rng.normal(size=(100,3))
        q = rng.normal(size=(13,7))
        orientation = Rotation.random(13,random_state=rng)
        q[:,3:] = orientation.as_quat()[:,[3,0,1,2]]
        local = np.array([-.05,.012,.02])
        p,r = placement(q,local,np.eye(3))
        lower,upper = bounds(p,r,vertices)
        for i in range(len(q)):
            placed = q[i,:3]+orientation[i].apply(vertices+local)
            self.assertTrue(np.all(placed>=lower[i]-1.e-12))
            self.assertTrue(np.all(placed<=upper[i]+1.e-12))

    def test_grasp_window_causal(self):
        from experiments.grip.grasp_window import history
        rng = np.random.default_rng(954)
        q = rng.normal(size=(701,45))
        tau = rng.normal(size=q.shape)
        touch = rng.random((len(q),2,33))
        at = np.array([63,190,500])
        x = history(q,tau,touch,at)
        self.assertEqual(x.shape,(3,2,47))
        np.testing.assert_array_equal(x[2,0,14:],touch[499:449:-1,0].mean(0))
        for a in (q,tau,touch):
            a[500:] = 1.e9
        np.testing.assert_array_equal(x,history(q,tau,touch,at))
        with self.assertRaises(ValueError):
            history(q,tau,touch,np.array([49]))

    def test_grouped_dynamic_calibration(self):
        from experiments.grip.train_grasp_dynamics import folds,regress,infer
        from experiments.grip.grasp_signals import history
        from experiments.grip.grasp_motor import dynamics
        rng = np.random.default_rng(128)
        seeds = np.repeat(np.arange(12),6)
        groups = np.repeat(np.arange(24),3)
        masks = list(folds(seeds))
        np.testing.assert_array_equal(np.sum(masks,axis=0),1)
        for held in masks:
            self.assertFalse(set(seeds[held])&set(seeds[~held]))
        q,dq,tau = rng.normal(size=(3,120,45))
        touch = rng.random(size=(120,2,33))
        x = history(q,dq,tau,touch,np.arange(50,121))
        np.testing.assert_allclose(x[-1],dynamics(q,dq,tau,touch)[-50:].mean(0))
        np.testing.assert_allclose(x[-1,1,-7:],tau[-50:,22:29].mean(0))
        xx = rng.normal(size=(len(seeds),68))
        y = xx[:,51:54]
        a = regress(xx,y,seeds,groups,'hands',.05,6.)
        b = regress(xx,y,seeds,groups,'all',.05,6.)
        altered = xx.copy()
        altered[:,47:] = 0.
        np.testing.assert_array_equal(infer(xx,a),infer(altered,a))
        self.assertLess(np.linalg.norm(infer(xx,b)-y),np.linalg.norm(infer(xx,a)-y))
        with self.assertRaises(ValueError):
            regress(xx,y,seeds+10**9,groups,'skin',.01,0.)

    def test_count_screened_not_physical(self):
        from experiments.stable.review_screened import compare
        def group(name,results):
            return dict(name=name,rows=[dict(seed=i,physical=True,accepted=x==1,pending=x<0)
                                        for i,x in enumerate(results)])
        a = group('a',[0,0,1,1,0])
        b = group('b',[0,1,1,0,-1])
        report = compare(a,b)
        self.assertEqual(report['paired'],dict(neither=1,first_only=1,second_only=1,both=1,pending=1))
        b['rows'][3]['seed'] = 1
        with self.assertRaises(ValueError):
            compare(a,b)

    def test_shell_rejects_bad_contact_without_receipt(self):
        from experiments.stable.review_screened import shell_violation
        row = dict(normal_N=.56,gap_mm=.2618,inside_mm=0.)
        self.assertEqual(shell_violation(dict(contacts=[row])),row)
        self.assertIsNone(shell_violation(dict(contacts=[dict(row,gap_mm=.25)])))
        self.assertIsNone(shell_violation(dict(contacts=[dict(row,normal_N=.5)])))
        self.assertTrue(shell_violation(dict(contacts=[dict(row,gap_mm=0.,inside_mm=.501)])))

    def test_mean_press_fixed_average(self):
        import torch
        from experiments.grip.mean_hand import MeanPress
        net = MeanPress().eval()
        for shape in ((280,),(5,280)):
            x = torch.randn(shape)
            with torch.no_grad():
                delta = net(x)[1]
                outputs = [member(x)[1] for member in net.heads]
                torch.testing.assert_close(delta,sum(outputs)/3.)
                self.assertLessEqual(float(delta.abs().max()),40.)

    def test_pressure_mean_loader(self):
        import torch
        from experiments.common.compress_net import Hand
        from experiments.grip.mean_hand import MeanPress
        from experiments.common.proprio import Packet
        q = np.zeros(45)
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        packet = Packet(q,q,q,imu,np.ones((2,33)))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'hand.pt'
            state = dict(model=MeanPress().state_dict(),mean_press=True,taxels=True)
            torch.save(state,p)
            hand = Hand(p)
            seq = np.stack([hand.correct(q,packet) for _ in range(50)])
            self.assertLessEqual(abs(np.diff(seq,axis=0)).max(),.000140001)
            np.testing.assert_array_equal(seq[:,:31],0.)
            self.assertTrue(abs(seq[:,31:]).max()>0.)
            torch.save(dict(state,taxels=False),p)
            with self.assertRaises(ValueError):
                Hand(p)

    def test_common_and_independent_errors(self):
        from experiments.grip.council_error import decompose,smooth
        common = np.ones((3,13,2))
        score = decompose(common)
        self.assertAlmostEqual(score['common_rms'],np.sqrt(2.))
        self.assertAlmostEqual(score['common_fraction'],1.)
        opposed = common*np.array([-1.,0.,1.])[:,None,None]
        score = decompose(opposed)
        self.assertAlmostEqual(score['common_fraction'],0.)
        self.assertAlmostEqual(score['member_rms'],score['spread_rms'])
        goals = np.full((2,14),25.)
        x = smooth(goals,np.zeros(14),4,24)
        np.testing.assert_array_equal(x[:4],0.)
        self.assertAlmostEqual(x[4,0],.14)
        self.assertLessEqual(abs(np.diff(x,axis=0)).max(),.1400001)

    def test_relative_press_channels(self):
        import torch
        from experiments.grip.relative_press import relative,RelativePress
        from experiments.grip.fine_features import fine
        from experiments.common.compress_net import NOMINAL
        from experiments.common.proprio import JOINTS
        from experiments.common.policy import OUT
        import mujoco as mj
        model = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
        q = np.arange(45)*.0123
        nominal = np.array([q[JOINTS.index(model.joint(j).name)] for j in model.actuator_trnid[:,0]])
        raw = fine(q,q+1.,np.ones((2,33)))
        x = np.concatenate((nominal[NOMINAL],raw,raw))
        z = relative(x)
        np.testing.assert_array_equal(relative(torch.tensor(x)).numpy(),z)
        np.testing.assert_array_equal(z[:22],x[:22])
        for i in (22,151):
            np.testing.assert_array_equal(z[i:i+14],0.)
            np.testing.assert_array_equal(z[i+14:i+21],q[31:38])
            np.testing.assert_array_equal(z[i+21:i+28],0.)
            np.testing.assert_array_equal(z[i+28:i+129],raw[28:])
        y = torch.tensor(x[None],dtype=torch.float32)
        self.assertEqual(RelativePress()(y)[1].shape,(1,14))

    def test_projection_only_enables_pad_axes_for_package(self):
        from types import SimpleNamespace
        from experiments.feedback.audit_hands import combine
        from experiments.grip.refined_hand import RefinedHand
        left = SimpleNamespace(correct=lambda base,packet:base+.01)
        ordinary = SimpleNamespace(correct=lambda base,packet:base-.02)
        refined = RefinedHand.__new__(RefinedHand)
        refined.correct = ordinary.correct
        nominal = np.zeros(45)
        plain = combine(nominal,None,left,ordinary)
        extra = combine(nominal,None,left,refined)
        np.testing.assert_array_equal(np.flatnonzero(extra!=plain),[41,43])
        np.testing.assert_array_equal(extra[[41,43]],-.02)
        np.testing.assert_array_equal(nominal,0.)

    def test_landing_intervention_is_sensor_local(self):
        from experiments.grip.landing_response import frozen
        from experiments.common.proprio import Packet
        imu = np.zeros((2,10))
        imu[:,0] = 1.
        def make(value):
            arrays = [np.full(45,value) for _ in range(3)]
            return Packet(*arrays,imu,np.full((2,33),value))
        a,b = make(1.),make(2.)
        self.assertIs(frozen(a,b,'live'),a)
        changed = frozen(a,b,'finger_skin')
        for k in ('q','tau'):
            delta = getattr(changed,k)-getattr(a,k)
            np.testing.assert_array_equal(np.flatnonzero(delta),np.arange(31,38))
        np.testing.assert_array_equal(changed.touch[1],1.)
        np.testing.assert_array_equal(changed.touch[0],2.)
        np.testing.assert_array_equal(a.touch,1.)
        self.assertIs(changed.dq,a.dq)
        np.testing.assert_array_equal(np.flatnonzero(frozen(a,b,'arm_tau').tau-a.tau),np.arange(15,22))
        with self.assertRaises(ValueError):
            frozen(a,b,'unknown')

    def test_refined_channels_and_command_bound(self):
        from types import SimpleNamespace
        from experiments.grip.refined_hand import RefinedHand
        hand = RefinedHand.__new__(RefinedHand)
        hand.palm = SimpleNamespace(step=lambda base,packet:np.full(7,.001))
        hand.digits = SimpleNamespace(step=lambda base,packet:np.array([.003,-.004]))
        hand.pressure = SimpleNamespace(correct=lambda base,packet:base+.002)
        goal = np.zeros(45)
        result = hand.correct(goal,None)
        np.testing.assert_array_equal(goal,0.)
        expected = np.zeros_like(goal)
        expected[31:38] = .003
        expected[[39,42]] = .002
        expected[[41,43]] = [.003,-.004]
        np.testing.assert_allclose(result,expected,rtol=0.,atol=1.e-12)
        hand.pressure = SimpleNamespace(correct=lambda base,packet:base+.04)
        with self.assertRaises(ValueError):
            hand.correct(goal,None)

    def test_reset_difference_does_not_wrap_unsigned_rgb(self):
        from experiments.feedback.reset_variation import difference
        x = np.array([0,5,255],dtype=np.uint8)
        self.assertEqual(difference(x,x[::-1]),dict(changed=2,max_abs=255.,mean_abs=170.))
        with self.assertRaises(ValueError):
            difference(x,x.astype(float))

    def test_palm_interference_windows(self):
        from experiments.paired.palm_interference import describe
        x = np.zeros((60000,7))
        x[39998,0] = .125
        x[39999,1] = 2.5
        x[42998,1] = 1.
        x[42999,6] = .01
        x[57000,0] = -.25
        row = describe(x)
        self.assertEqual(row['pre_max_mrad'],.125)
        self.assertEqual(row['grasp_max_mrad'],2.5)
        self.assertEqual(row['post_max_mrad'],.25)
        self.assertEqual(row['post_peak_ms'],57001)
        self.assertEqual(row['post_above_001_ms'],1)
        with self.assertRaises(ValueError):
            describe(x[:46000])

    def test_palm_probe_rejects_an_early_drive(self):
        import torch
        from experiments.grip.palm_feedback import PalmNet
        from experiments.paired.palm_trial import prime,modify
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 8
            model = PalmNet().eval()
            imu = np.zeros((n,2,10))
            imu[:,:,0] = 1.
            q = np.zeros((n,45))
            np.savez(root/'packets.npz',q=q,dq=q,tau=q,imu=imu,touch=np.zeros((n,2,33)))
            np.savez(root/'world.npz',nominal=q)
            with torch.no_grad():
                for weight in model.parameters():
                    weight.zero_()
                model.angles[-1].bias.fill_(1.)
            path = root/'palm.pt'
            torch.save(model.state_dict(),path)
            feedback,last = prime(path,root,stop=n)
            self.assertIsNotNone(feedback)
            np.testing.assert_array_equal(modify(feedback,q[0],last),q[0])
            with torch.no_grad():
                model.modulate[-1].bias.fill_(1.)
            torch.save(model.state_dict(),path)
            self.assertEqual(prime(path,root,stop=n),(None,1))

    def test_palm_correction_matches_offline_bands(self):
        import torch
        from types import SimpleNamespace
        from experiments.grip.palm_feedback import PalmFeedback,PalmNet,channels,SLEW
        from experiments.grip.train_palm_feedback import prediction
        from experiments.grip.train_pad_feedback import bands
        rng = np.random.default_rng(4138)
        q,tau,goal = rng.normal(size=(3,220,45))
        skin = rng.uniform(0.,2.,(len(q),2,33))
        x = bands(channels(goal,q,tau,skin))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'palm.pt'
            net = PalmNet().eval()
            with torch.no_grad():
                net.modulate[-1].bias.fill_(2.)
            torch.save(net.state_dict(),path)
            palm = PalmFeedback(path)
            offline = prediction(net,x)
            entries = []
            for i,base in enumerate(goal):
                delta = palm.step(base,SimpleNamespace(q=q[i],tau=tau[i],touch=skin[i]))
                np.testing.assert_allclose(delta*1000.,offline[i],rtol=0.,atol=1.e-6)
                entries.append(delta)
            self.assertLessEqual(np.abs(np.diff(entries,axis=0)).max(),SLEW+1.e-12)
            self.assertGreater(np.max(np.abs(entries)),0.)

    def test_pregrasp_probes_are_motor_only_and_rejoin(self):
        from experiments.feedback.pickup_height import drive,LENGTH,PROBES
        base = np.zeros((LENGTH,45))
        delta = np.arange(1.,8.)
        lag = 25
        for key,mm in PROBES.items():
            v = drive(base,lag,delta,mm)
            np.testing.assert_array_equal(v[:101+lag],base[:101+lag])
            np.testing.assert_array_equal(v[2100+lag:],base[2100+lag:])
            np.testing.assert_array_equal(v[:,:31],0.)
            np.testing.assert_array_equal(v[:,38:],0.)
            np.testing.assert_allclose(v[1200+lag,31:38],delta*mm*.001)
            if key in ('control','repeat'):
                np.testing.assert_array_equal(v,base)
        with self.assertRaises(ValueError):
            drive(base,lag,delta,.21)
        np.testing.assert_array_equal(base,0.)

    def test_pickup_statistics_do_not_select_success(self):
        from experiments.perception.pickup_gap_report import representatives,summary
        pose = dict(tool_in_palm_mm=[1.,2.,3.],axis_in_palm=[0.,0.,1.])
        bad = dict(seed=1,before=pose,onset=pose,violations=4,before_lift=1,max_gap_mm=.251,index_delay_ms=None)
        good = dict(bad,violations=0,before_lift=0,max_gap_mm=.25)
        rows = [bad,good,dict(good,seed=2)]
        selected = representatives(rows)
        self.assertEqual(selected,[bad,rows[-1]])
        stats = summary(selected)
        self.assertEqual((stats['records'],stats['affected'],stats['both']),(2,1,1))
        with self.assertRaises(ValueError):
            summary([dict(good,max_gap_mm=.251)])

    def test_heel_and_floor_projection(self):
        from experiments.bare.heel_order import gaps,first
        profile = (np.array([[-.175,0.,-.026]]),np.array([0.,0.,-.025675]),
                   np.array([.0275,.000325]),1.039)
        q = np.zeros((2,67))
        q[:,55] = 1.065
        q[0,56] = 1.
        q[1,[56,58]] = np.cos(.002),-np.sin(.002)
        result = gaps(q,profile)
        np.testing.assert_allclose(result[0],0.,atol=1.e-10)
        self.assertLess(result[1,0],result[1,1])
        self.assertEqual(first(np.array([12,13]),result[:,0]<-.1),13)
        self.assertIsNone(first(np.array([12,13]),result[:,1]<-1.))

    def test_pressure_pool_keeps_failures_excludes_test_resets(self):
        from experiments.grip.stroke_pool import include,CUTOFF
        domain = dict(seed=CUTOFF,pulse=None,rgb_lag_ms=31)
        meta = dict(domain=domain,scope='full-development')
        self.assertTrue(include(meta,45182,set()))
        self.assertFalse(include(meta,45181,set()))
        self.assertFalse(include(meta,45182,{CUTOFF}))
        self.assertFalse(include(dict(meta,intervention='swap'),45182,set()))
        domain['seed'] += 1
        self.assertFalse(include(meta,60000,set()))

    def test_transfer_contributions_telescope(self):
        from experiments.grip.history_transfer import summarize
        rng = np.random.default_rng(349)
        x,y = rng.normal(size=(2,10,2))
        chosen = np.arange(10)>2
        actual = np.sum((y-x)*(x+y),axis=1)[chosen].mean()
        self.assertAlmostEqual(actual,summarize(y,chosen)['rms_mm']**2-summarize(x,chosen)['rms_mm']**2)

    def test_common_air_window_stops_before_material(self):
        from experiments.grip.history_pairs import common_air,window
        a = np.zeros(1500)
        b = a.copy()
        self.assertEqual(common_air(a,b),1250)
        a[1230] = 1.
        b[1200] = 1.e-10
        end = common_air(a,b)
        self.assertEqual(end,1200)
        rel = np.zeros((1500,3))
        rel[end:,0] = 4.
        self.assertEqual(window(rel,a,end)['rms_mm'],0.)
        self.assertGreater(window(rel,a,1250)['rms_mm'],0.)
        a[249] = .01
        with self.assertRaises(ValueError):
            common_air(a,b)

    def test_motor_history_ring(self):
        from experiments.grip.history_motor import Bands,LAGS,Trust
        from experiments.grip.stroke_observation import LAGS as reference
        import torch
        rng = np.random.default_rng(447)
        self.assertEqual(LAGS,reference)
        raw = rng.normal(size=(5401,2,68))
        buffer = Bands()
        for i,v in enumerate(raw):
            buffer.append(v)
            if i in (0,49,2123,2649,2670,5399,5400):
                values = buffer.read()
                for j,lag in enumerate(LAGS):
                    indices = np.maximum(0,i-lag-np.arange(50))
                    np.testing.assert_array_equal(values[j],raw[indices].mean(0))
        model = Trust().eval()
        self.assertEqual(tuple(model(torch.zeros(8,5,2,68)).shape),(8,))
        confidence = float(model(torch.zeros(5,2,68)).detach())
        self.assertTrue(0.<confidence<1.)

    def test_stroke_bands_and_split(self):
        from experiments.grip.stroke_observation import observations,LAGS
        from experiments.grip.stroke_observer_probe import estimate
        from experiments.grip.grasp_motor import dynamics
        rng = np.random.default_rng(128)
        raw = {k:rng.normal(size=(2900,45)) for k in ('q','dq','tau')}
        raw['touch'] = rng.uniform(0.,2.,(2900,2,33))
        values = dynamics(**raw)
        ids = np.array([2711,2761,2892])
        signals = observations(raw,ids)
        for i,t in enumerate(ids):
            for j,lag in enumerate(LAGS):
                np.testing.assert_allclose(signals[i,j],values[t-lag-50:t-lag].mean(0),atol=1.e-11)
        split = np.array([False,False,True])
        target = rng.normal(size=(3,2,3))
        with self.assertRaises(ValueError):
            estimate(signals,target,np.array([1,2,1]),split,'fixed')
        pred = estimate(signals,target,np.arange(3),split,'all')
        target[2] += 1e6
        np.testing.assert_array_equal(pred,estimate(signals,target,np.arange(3),split,'all'))

    def test_stale_bands_equal_delayed_raw(self):
        from experiments.grip.train_pad_feedback import bands
        from experiments.grip.pad_sensitivity import delayed
        from experiments.grip.pad_negatives import stale,SLICES
        raw = np.random.default_rng(411).normal(size=(321,30))
        ids = np.arange(321)
        for span in SLICES:
            shifted = raw.copy()
            part = slice(*span)
            shifted[:,part] = delayed(raw[:,part],85)
            np.testing.assert_allclose(stale(bands(raw),ids,85,span),bands(shifted),atol=1.e-12)
        with self.assertRaises(ValueError):
            stale(bands(raw),ids,85,(0,12))

    def test_only_past_sensor_values_for_delay(self):
        from experiments.grip.pad_sensitivity import delayed,difference
        x = np.arange(60).reshape(10,2,3)
        np.testing.assert_array_equal(delayed(x,0),x)
        np.testing.assert_array_equal(delayed(x,3),x[[0,0,0,0,1,2,3,4,5,6]])
        for invalid in (-1,10):
            with self.assertRaises(ValueError):
                delayed(x,invalid)
        a = np.zeros((23,2))
        b = a.copy()
        b[10:20,1] = -1.5
        diff = difference(a,b)
        self.assertEqual(diff['first_ms'],11)
        self.assertEqual(diff['max_change_mrad'],1.5)
        self.assertEqual(diff['change_above_1mrad_ms'],10)

    def test_interior_bound_keeps_all_convex_combinations(self):
        from experiments.grip.pad_overlap import interior
        rng = np.random.default_rng(814)
        vertices = rng.normal(size=(38,3))
        inside = rng.dirichlet(np.ones(len(vertices)),size=40) @ vertices
        points = np.vstack([vertices,inside,[[100.,0.,0.],[0.,-50.,2.]]])
        np.testing.assert_array_equal(interior(points,vertices),np.arange(len(vertices)+len(inside)))

    def test_pad_inputs_and_causal_smoothing(self):
        import torch
        from types import SimpleNamespace
        from experiments.grip.pad_feedback import PadFeedback,PadNet,channels,NOMINAL
        from experiments.grip.train_pad_feedback import bands,smooth
        rng = np.random.default_rng(4137)
        q,tau,goal = rng.normal(size=(3,120,45))
        skin = rng.uniform(0.,2.,(len(q),2,33))
        x = channels(goal,q,tau,skin)
        np.testing.assert_array_equal(x[:,:12],goal[:,NOMINAL])
        np.testing.assert_array_equal(x[:,12:19],q[:,22:29])
        np.testing.assert_array_equal(x[:,19:26],tau[:,22:29])
        np.testing.assert_allclose(x[:,26:].sum(1),skin[:,1].sum(1))
        filtered = bands(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'pad.pt'
            net = PadNet().eval()
            torch.save(net.state_dict(),path)
            pad = PadFeedback(path)
            offline = smooth(net(torch.tensor(filtered,dtype=torch.float32)).detach().numpy())
            for i,base in enumerate(goal):
                delta = pad.step(base,SimpleNamespace(q=q[i],tau=tau[i],touch=skin[i]))
                np.testing.assert_allclose(pad.filtered.ravel(),filtered[i],rtol=0.,atol=1.e-12)
                np.testing.assert_allclose(offline[i],delta,rtol=0.,atol=1.e-8)

    def test_loaded_link_bounds(self):
        from experiments.tamping.ungrip_geometry import loaded_links
        candidates = [{4},{8,3},set(),{11}]
        result = list(loaded_links(np.array([.51,.7,.5,1.]),candidates))
        self.assertEqual(result,[(4,False),(3,True),(8,True),(11,False)])
        with self.assertRaises(ValueError):
            list(loaded_links(np.array([.51,.7,.51,1.]),candidates))
        with self.assertRaises(ValueError):
            list(loaded_links(np.array([.51,np.nan,.5,1.]),candidates))

    def test_ungrip_motor_probes(self):
        from experiments.tamping.ungrip_search import perturb,PROBES
        from experiments.tamping.check_ungrip import compare
        for spec in PROBES.values():
            v = perturb(spec)
            self.assertLessEqual(abs(v).max(),.04)
            self.assertLess(abs(np.diff(v,axis=0)).max(),.0002)
            np.testing.assert_array_equal(v[:101],0.)
            np.testing.assert_array_equal(v[501:],0.)
            self.assertEqual(set(np.flatnonzero(abs(v).max(0))),set(spec))
        with self.assertRaises(ValueError):
            perturb({30:.01})
        with self.assertRaises(ValueError):
            compare([dict(seed=20)]*2)

    def test_proximal_lower_bound_and_lag(self):
        from experiments.common.proximal_gap import load_floor,runs
        from experiments.stable.review_screened import screen
        t = np.zeros((8,2,33))
        n = np.zeros((8,3))
        t[2:4,1,7:11] = .25
        t[6,1,10] = .51
        t[...,11:14] = 2.
        t[:,0,7:11] = 9.
        n[[1,2,5],1] = 1.
        self.assertEqual(runs(np.flatnonzero(load_floor(t,n)>.5)),[[1,2],[5,5]])
        self.assertFalse(runs(np.array([],dtype=int)))
        with self.assertRaises(ValueError):
            load_floor(t,np.roll(n,1,axis=0))
        with self.assertRaises(ValueError):
            screen(None,None,proximal=True)

    def test_exposure_audit_requires_every_frame(self):
        from experiments.common.exposure_shell import summarize
        touch = dict(ms=100,normal_N=1.,gap_mm=.04,inside_mm=.01)
        shell = dict(samples=[0,100,200],contacts=[dict(touch,side='left'),dict(touch,side='right'),
                                                 dict(touch,side='right',ms=200,gap_mm=.26)])
        result = summarize(shell,201)
        self.assertEqual(len(result['right']['violations']),1)
        self.assertFalse(result['left']['violations'])
        shell['samples'].pop(1)
        with self.assertRaises(ValueError):
            summarize(shell,201)

    def test_relative_loader_contract(self):
        import torch
        from experiments.common.compress_net import Hand
        from experiments.grip.fine_features import FinePress
        from experiments.grip.relative_press import RelativePress,relative
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'right.pt'
            base = FinePress().eval()
            state = dict(model=base.state_dict(),taxels=True)
            x = torch.randn(24,280)
            torch.save(state,path)
            plain = Hand(path)
            self.assertIs(type(plain.model),FinePress)
            torch.testing.assert_close(plain.model(x)[1],base(x)[1],rtol=0.,atol=0.)
            torch.save(dict(state,tracking=True),path)
            tracking = Hand(path)
            self.assertIs(type(tracking.model),RelativePress)
            torch.testing.assert_close(tracking.model(x)[1],base(relative(x))[1],rtol=0.,atol=0.)
            for conflict in (dict(taxels=False),dict(memory_ms=[300]),dict(mean_press=True)):
                torch.save({**state,'tracking':True,**conflict},path)
                with self.assertRaises(ValueError):
                    Hand(path)

    def test_pool_exposures(self):
        from experiments.transformer.train_enriched import pooled
        x = np.arange(20).reshape(10,2)
        y = pooled(x)
        self.assertEqual(y[:,0].tolist(),[0,3,7,10,13,17])
        self.assertEqual(y[:,1].tolist(),[1,4,8,11,14,18])

    def test_offline_contact_metric(self):
        import torch
        from experiments.grip.alignment_loss import loss
        true = torch.zeros(3,14)
        transforms = torch.eye(6,7)[None].repeat(3,1,1)
        lateral,vertical = true.clone(),true.clone()
        lateral[:,0] = 1.
        vertical[:,2] = 1.
        self.assertEqual(loss(true,true,transforms).item(),0.)
        self.assertGreater(loss(lateral,true,transforms),loss(vertical,true,transforms))
        predicted = lateral.requires_grad_()
        loss(predicted,true,transforms).backward()
        self.assertTrue((predicted.grad[:,0]>0.).all())
        self.assertFalse(predicted.grad[:,1:].any())

    def test_pair_frame_invariance(self):
        from experiments.grip.pair_feedback import relative
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(815)
        points = rng.normal(size=(6,2,3))*500
        rotations = Rotation.random(12,random_state=rng).as_matrix().reshape(6,2,3,3)
        extra = Rotation.from_euler('xyz',[.2,.7,-.3]).as_matrix()
        x = relative(points,rotations)
        self.assertEqual(x.shape,(6,12))
        np.testing.assert_allclose(x,relative(points@extra.T+500,extra@rotations),atol=1.e-9)
        np.testing.assert_allclose(x[1],relative(points[1],rotations[1]))

    def test_machine_inputs(self):
        import torch
        from experiments.stable.stable_net import Machine
        eyes = Machine().eval()
        x = torch.zeros(2,2,32,32,3,dtype=torch.uint8)
        x[1,:,:,4:8,0] = 255
        self.assertEqual(eyes(x).shape,(2,8))
        self.assertFalse(torch.equal(eyes(x)[0],eyes(x)[1]))

    def test_visual_context(self):
        x = np.random.default_rng(84).normal(size=(50,7))
        a = components(x,5)
        self.assertEqual(a.shape,(50,76))
        x[:,5:] = 30
        np.testing.assert_array_equal(a,components(x,5))
        with self.assertRaises(ValueError):
            components(np.ones((10,8)),5)
