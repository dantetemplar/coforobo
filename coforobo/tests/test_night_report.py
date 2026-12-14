"""Check evidence and references before publishing the local report."""
from html.parser import HTMLParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import urlparse

from coforobo.night.night_report import html
from coforobo.night.night_shift import NIGHT, ROOT
from coforobo.night.night_summary import matched_breakdown, warp_evidence, warp_results


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []
        self.sections = set()
        self.videos = []

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if 'id' in data:
            self.sections.add(data['id'])
        for key in ('href', 'src', 'poster'):
            if key in data:
                self.targets.append(data[key])
        if tag == 'video':
            self.videos.append(data['src'])


class ReportTests(unittest.TestCase):
    @unittest.skipUnless((NIGHT / 'results.json').exists(), 'run make night-report')
    def test_published_snapshot(self):
        page = (NIGHT / 'index.html').read_text()
        self.assertEqual(page, html(json.loads((NIGHT / 'results.json').read_text())))
        links = Links()
        links.feed(page)
        self.assertCountEqual(links.videos, ['stream.mp4', 'warp_stream_v1.mp4', 'early.mp4'])
        for target in links.targets:
            ref = urlparse(target)
            self.assertFalse(ref.scheme or ref.netloc, target)
            if ref.fragment:
                self.assertIn(ref.fragment, links.sections)
            else:
                destination = (NIGHT / ref.path).resolve()
                self.assertTrue(destination.is_relative_to(ROOT), target)
                self.assertTrue(destination.exists(), target)
                if destination.is_file():
                    self.assertGreater(destination.stat().st_size, 0, target)

    @unittest.skipUnless((NIGHT / 'MORNING.md').exists(), 'run make night-report')
    def test_morning_summary_uses_current_snapshot(self):
        from coforobo.night.morning import handoff
        data = json.loads((NIGHT / 'results.json').read_text())
        summary = handoff(data)
        self.assertEqual(summary, (NIGHT / 'MORNING.md').read_text())
        push = data['mujoco']['push']
        self.assertIn(f"{push['candidate_pass']}/{push['pairs']}", summary)
        self.assertIn('14,04 Н', summary)
        self.assertIn('12,033 Н', summary)
        self.assertIn('make night-verify', summary)

    def test_sealed_report_refresh_rejected_before_publication(self):
        from unittest.mock import patch
        from coforobo.night.night_summary import snapshot
        with TemporaryDirectory() as d, patch('coforobo.night.night_summary.NIGHT', Path(d)):
            (Path(d) / 'checksums.json').touch()
            with self.assertRaisesRegex(FileExistsError, 'sealed'):
                snapshot()
            self.assertFalse((Path(d) / 'paired.json').exists())

    def test_aborted_warp_is_not_a_zero_load(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'refusal.json'
            path.with_suffix('.log').write_text('0.00s z=1.0649 grip=[0 0 0] fork=0.00 pad=0.00 dose=0%\n'
                                                '11.00s z=1.1829 grip=[39 17 5] fork=32.61 pad=0.00 dose=0%\n'
                                                'ValueError: Stereo scene inconsistent with joint history\n')
            sample = warp_evidence(path)
            self.assertEqual(sample['sampled_fork_lower_bound'], 32.61)
            self.assertNotIn('final_dose', sample)
            self.assertNotIn('fork_over_ms', sample)

    def test_interrupted_measurements_are_separate_from_success(self):
        import numpy as np
        from coforobo.night.audit_warp import check, load
        with TemporaryDirectory() as d:
            path = Path(d) / 'refused.json'
            partial = path.with_suffix('.partial.npz')
            np.savez(partial, interrupted=True, dt=.02, fork_n=[1., 12., 12.5, 14.], dose=[0., 0., 0., 0.])
            summary = warp_evidence(path)
            self.assertEqual(summary['partial_peak_N'], 14.)
            self.assertEqual(summary['fork_over_ms'], 40)
            self.assertNotIn('final_dose', summary)
            with self.assertRaisesRegex(ValueError, 'Partial Warp log'):
                check(load(partial))

    def test_probe_uses_post_action_pose_and_pre_peak_time(self):
        import numpy as np
        from coforobo.night.night_summary import relief_probe
        from unittest.mock import Mock
        observer = Mock()
        observer.fraction.return_value = .73
        force = np.zeros(1400)
        q = np.zeros((1400, 60))
        controls = np.zeros((1400, 45))
        data = dict(dt=.02, max_relief_mm=1., fork_n=force, actions=controls,
                    qpos_before=q, relief_mm=np.zeros_like(force))
        self.assertIsNone(relief_probe(data, observer))
        force[65] = 15.
        force[60] = 9.
        controls[60, 24] = .012
        q[61, 31] = .007
        data['relief_mm'][60] = .36
        trial = relief_probe(data, observer)
        self.assertAlmostEqual(trial['thumb_demand_mm'], .5)
        self.assertEqual(trial['observer_demand_mm'], .73)
        self.assertEqual(trial['logged_relief_mm'], .36)
        self.assertEqual(trial['peak_window_start_ms'], 1300)
        self.assertEqual(trial['before_N'], 9.)
        np.testing.assert_array_equal(observer.fraction.call_args.args[1], q[61, 31:38])
        with self.assertRaisesRegex(ValueError, 'unmodified'):
            relief_probe(dict(data, wrist_weights=[]), observer)

    def test_matched_seed_breakdown_includes_failures(self):
        data = {'dino-push-712-01': {'failure': 'Failed grasp at 5.2s'},
                'stream_v1-push-712-01': {'dose': 1., 'stream_active_ms': 2100,
                                          'push': [1930, 3, 5], 'shift_mm': 9.},
                'dino-push-712-02': {'dose': 1.}}
        result = matched_breakdown(data, 'push', [(712, 1)])
        self.assertEqual(result['by_seed'][0]['total'], 1)
        self.assertEqual(result['by_seed'][0]['baseline'], 0)
        self.assertEqual(result['by_seed'][0]['candidate'], 1)
        self.assertEqual(result['by_seed'][0]['delay_ms'], 170)
        self.assertEqual(result['reasons']['dino']['Failed grasp'], 1)

    def test_reset_check_does_not_trust_matching_but_wrong_inputs(self):
        from coforobo.night.night_verify import validate_reset
        expected = [.38, .05, 44., .004, .003]
        row = dict(scene=expected.copy(), push=[1700, -5., 8.])
        validate_reset(row, expected, [1700, -5., 8.])
        with self.assertRaisesRegex(ValueError, 'Wrong trial impulse'):
            validate_reset(row, expected, [1701, -5., 8.])
        with self.assertRaisesRegex(ValueError, 'Wrong Warp impulse'):
            validate_reset({'scene': expected, 'disturbance': None}, expected, [1700, -5., 8.])
        with self.assertRaisesRegex(ValueError, 'Missing perturbation'):
            validate_reset({'scene': expected}, expected, None)
        row['scene'][3] += .001
        with self.assertRaises(AssertionError):
            validate_reset(row, expected, row['push'])

    @unittest.skipUnless((NIGHT / 'cuda_latency_light.json').exists(), 'requires archived benchmark')
    def test_latency_uses_actual_calls(self):
        from coforobo.policies.latency_stats import checked_profile
        data = json.loads((NIGHT / 'cuda_latency_light.json').read_text())
        report = checked_profile(data, cuda=True)
        self.assertEqual(report['measured']['dino']['n'], 120)
        self.assertEqual(report['cpu']['n'], 24)
        data['cpu_dino']['median_ms'] += 1
        with self.assertRaisesRegex(ValueError, 'CPU comparison'):
            checked_profile(data, cuda=True)
        data['raw_ms']['dino'][0] = 10000
        with self.assertRaisesRegex(ValueError, 'Reported latency'):
            checked_profile(data, cuda=True)
        data['raw_ms']['dino'].pop()
        with self.assertRaisesRegex(ValueError, 'Incomplete latency trace'):
            checked_profile(data, cuda=True)

    def test_margin_rejects_unpaired_imputation_and_displays_boundary(self):
        from coforobo.night.night_summary import load_margin
        from coforobo.night.night_report import load_table
        failed = dict(seed=1, index=2, dose=1., failure='Overload', fork_n=13.)
        self.assertFalse(load_margin([failed]))
        stats = load_margin([failed, dict(seed=1, index=3, dose=1., fork_n=11.9999928),
                             dict(seed=1, index=4, dose=1., fork_n=10.)])
        self.assertEqual((stats['observed'], stats['within_half_N']), (2, 1))
        self.assertEqual(stats['closest_case'], [1, 3])
        self.assertIn('0,000007', load_table({'push': {'load_margin': stats}}))

    def test_warp_observer_cannot_replace_primary_in_overview(self):
        from coforobo.night.night_report import overview
        example = dict(mujoco={'push': dict(candidate_pass=50, pairs=60)},
                       warp={'comparisons': [dict(baseline='stream_v1', candidate='observer', pushed=True,
                                                  pairs=5, candidate_pass=5),
                                             dict(baseline='dino', candidate='stream_v1', pushed=True,
                                                  pairs=6, candidate_pass=3)]})
        text = overview(example)
        self.assertIn('50 из 60', text)
        self.assertIn('3 из 6', text)
        self.assertNotIn('5 из 5', text)

    def test_wrist_summary_excludes_missing_measurements(self):
        from coforobo.night.morning import wrist_findings
        records = [dict(seed=9741, index=3, pushed=True, method=m, fork_N=f)
                   for m, f in [('stream_v1', 12.2), ('observer', 14.24), ('dino', 223.85)]]
        records.append(dict(seed=9741, index=5, pushed=True, method='stream_v1', fork_N=10.))
        self.assertIn('12,20 → 14,24 Н', wrist_findings(records))
        self.assertIn('позе 03 с толчком', wrist_findings(records))

    def test_lead_excludes_unpaired_and_dual_limit_failures(self):
        from coforobo.night.night_report import lead_section
        common = dict(index=2, pushed=True, trial='02_push_stream_v1', recorded_net_N=11., mujoco_ok=True)
        base = [common, dict(common, trial='unpaired')]
        lead = [dict(common, recorded_net_N=12.1)]
        page = lead_section(base, lead)
        self.assertIn('<td>С упреждением</td><td>1 / 1</td><td>0 / 1</td>', page)
        self.assertIn('<td>Исходный</td><td>1 / 1</td><td>1 / 1</td>', page)
        self.assertNotIn('2 / 2', page)

    def test_receipt_requires_same_files_and_hashes(self):
        from coforobo.night.night_verify import compare_receipt
        expected = {'weights': '123', 'demo': '234'}
        compare_receipt(expected, expected.copy())
        for changed in ({'weights': '123'}, dict(expected, demo='345'), dict(expected, new='456')):
            with self.assertRaisesRegex(ValueError, 'Changed, missing or new'):
                compare_receipt(expected, changed)

    def test_mixed_warp_denominators(self):
        paths = []
        with TemporaryDirectory() as d:
            for i, method in enumerate(['stream_v1', 'dino', 'stream_v1', 'stream_v1']):
                row = dict(seed=9741, scene=[.38, .05, 44., .004, .003], index=int(i == 2),
                           disturbance=[1400, 7., -8.], method=method, observer=i == 3,
                           success=i != 1, metrics={'limits': {'fork_n': {'peak': 9.3}}},
                           failure='No verified grasp' if i == 1 else None)
                path = Path(d) / f'{i}.json'
                path.write_text(json.dumps(row))
                paths.append(path)
            report = warp_results(paths)
            self.assertEqual(len(report['records']), 4)
            main, observer = report['comparisons']
            self.assertEqual((main['base_pass'], main['candidate_pass'], main['pairs']), (0, 1, 1))
            self.assertEqual((observer['base_pass'], observer['candidate_pass'], observer['pairs']), (1, 1, 1))
            from coforobo.night.night_report import wrist_section
            page = wrist_section(report['records'])
            self.assertEqual(page.count('9,30 → 9,30'), 1)
            self.assertIn('да → да', page)
            self.assertIn('— → —', page)
            row['scene'][0] = .37
            paths[-1].write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, 'Different conditions'):
                warp_results(paths)
