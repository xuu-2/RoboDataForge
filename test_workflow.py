import http.cookiejar
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import h5py
import numpy as np

import robot_data_ops as ops
import workflow
import quality_gate


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'raw.h5'
        with h5py.File(self.source, 'w') as h:
            h['t'] = np.arange(20) / 10
            h['q'] = np.zeros((20, 2))
            h['u'] = np.ones((20, 2))
            h['rgb'] = np.zeros((20, 3, 4, 3), np.uint8)
        config = dict(mapping=dict(timestamp='t', timestamp_unit='s', state='q', action='u',
            cameras={'front': 'rgb'}, aligned=True, action_semantics='absolute_joint_position',
            robot_type='fixture', task='fixture'), operators=[dict(name='finite')],
            export=dict(fps=10, timestamp_tolerance_s=.002))
        self.config = self.root / 'config.json'
        self.config.write_text(json.dumps(config))
        self.case = self.root / 'case'
        workflow.prepare(self.source, self.config, self.case)
        self.manifest = self.case / 'candidates/manifest.json'

    def tearDown(self):
        self.temp.cleanup()

    def test_technical_pass_never_approves_human_qc(self):
        report = workflow.technical_qc(self.manifest)
        self.assertEqual(report['status'], 'passed')
        self.assertFalse(report['training_approved'])
        self.assertEqual(report['human_qc_status'], 'not_evaluated')
        self.assertEqual(set(report['remaining_checks']), set(workflow.CHECKS))

    def test_changed_source_fails_technical_qc(self):
        with h5py.File(self.source, 'a') as h:
            h['q'][0] = 3
        report = workflow.technical_qc(self.manifest)
        self.assertEqual(report['status'], 'failed')
        self.assertFalse(report['source_unchanged'])

    def test_verification_export_requires_quarantine(self):
        with self.assertRaisesRegex(ValueError, 'quarantine'):
            ops.export_lerobot(self.manifest, None, self.root / 'training', 'local/test',
                               'openpi-v21', verification_only=True)

    def test_workbench_authentication_frame_access_and_incomplete_approval(self):
        executors = self.root / 'executors.json'
        executors.write_text('{}')
        process = subprocess.Popen([sys.executable, str(Path(workflow.__file__)), 'serve',
            '--case', str(self.case), '--executors', str(executors), '--port', '0'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            session = self.case / 'web-session.json'
            for unused in range(100):
                if session.exists(): break
                if process.poll() is not None: self.fail('Workbench failed to start')
                time.sleep(.1)
            self.assertTrue(session.exists())
            port = json.loads(session.read_text())['port']
            url = f'http://127.0.0.1:{port}'
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(url + '/api/status')
            self.assertEqual(error.exception.code, 401)
            token = (self.case / '.web-token').read_text()
            opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
            opener.open(url + '/?token=' + token).close()
            with opener.open(url + '/api/status') as response:
                status = json.load(response)
            self.assertEqual(status['frames'], 20)
            with opener.open(url + '/api/frame?camera=front&frame=0') as response:
                self.assertEqual(response.headers['Content-Type'], 'image/jpeg')
                self.assertGreater(len(response.read()), 100)
            request = urllib.request.Request(url + '/api/review', data=b'{}',
                headers={'Content-Type': 'application/json', 'X-QC-Token': token})
            with self.assertRaises(urllib.error.HTTPError) as error:
                opener.open(request)
            self.assertEqual(error.exception.code, 400)
            self.assertEqual(json.loads((self.case / 'workflow_state.json').read_text())['human_qc_status'], 'not_required')
            self.assertFalse(list((self.case / 'reviews').glob('*.json')))
        finally:
            process.terminate()
            process.wait(timeout=10)

    def test_clean_sample_auto_pass_has_no_fake_human_review(self):
        state = json.loads((self.case / 'workflow_state.json').read_text())
        self.assertEqual(state['quality_status'], 'auto_pass')
        decision = json.loads(Path(state['latest_decision']).read_text())
        self.assertFalse(decision['human_reviewed'])
        self.assertIsNone(decision['reviewer'])
        self.assertEqual(quality_gate.validate_release(self.manifest, state['latest_decision']), 'automatic')

    def test_unresolved_events_enter_qc_without_conversion(self):
        config = json.loads(self.config.read_text())
        config['routing'] = {'require_independent_sensor_timestamps': True}
        self.config.write_text(json.dumps(config))
        case = self.root / 'review-case'
        result = workflow.prepare(self.source, self.config, case)
        self.assertEqual(result['routing']['decision'], 'needs_review')
        self.assertIsNone(json.loads((case / 'workflow_state.json').read_text())['latest_decision'])
        with self.assertRaisesRegex(ValueError, 'decision'):
            workflow.execute_exports(case, self.root / 'not-even-an-executor.json', False)
        self.assertFalse((case / 'exports').exists())
        self.assertFalse((case / 'quarantine').exists())

    def test_rejected_input_is_recorded_and_not_converted(self):
        config = json.loads(self.config.read_text())
        config['mapping']['action'] = 'missing_action'
        self.config.write_text(json.dumps(config))
        case = self.root / 'reject-case'
        result = workflow.prepare(self.source, self.config, case)
        self.assertEqual(result['routing']['decision'], 'rejected')
        self.assertTrue(self.source.exists())
        self.assertFalse((case / 'exports').exists())
        self.assertFalse((case / 'candidates/manifest.json').exists())

    def test_human_pass_releases_review_case_but_rejection_blocks_it(self):
        config = json.loads(self.config.read_text())
        config['routing'] = {'require_independent_sensor_timestamps': True}
        self.config.write_text(json.dumps(config))
        case = self.root / 'manual-case'
        workflow.prepare(self.source, self.config, case)
        manifest = case / 'candidates/manifest.json'
        approved = case / 'fixture-approved.json'
        ops.review(manifest, approved, 'synthetic-fixture-reviewer', 'approved',
                   'Automated contract test on synthetic data only', list(workflow.CHECKS))
        self.assertEqual(quality_gate.validate_release(manifest, approved), 'human')
        rejected = case / 'fixture-rejected.json'
        ops.review(manifest, rejected, 'synthetic-fixture-reviewer', 'rejected', 'Synthetic rejection test', [])
        state = json.loads((case / 'workflow_state.json').read_text())
        state.update(quality_status='rejected', latest_decision=str(rejected))
        (case / 'workflow_state.json').write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, 'Rejected'):
            quality_gate.validate_release(manifest, approved)

    def test_automatic_pass_invalidates_when_source_changes(self):
        state = json.loads((self.case / 'workflow_state.json').read_text())
        with h5py.File(self.source, 'a') as h:
            h['q'][0] = 3
        with self.assertRaisesRegex(ValueError, 'Rejected'):
            quality_gate.validate_release(self.manifest, state['latest_decision'])

    def test_handled_gap_can_auto_pass_but_unresolved_jitter_cannot(self):
        m = json.loads(self.manifest.read_text())
        technical = workflow.technical_qc(self.manifest)
        m['events'] = [dict(operator='time_gap', disposition='split')]
        self.assertEqual(quality_gate.classify(m, technical)['decision'], 'auto_pass')
        m['events'].append(dict(operator='jitter', disposition='review'))
        self.assertEqual(quality_gate.classify(m, technical)['decision'], 'needs_review')

    def test_drop_fraction_can_route_to_review_or_rejection(self):
        m = json.loads(self.manifest.read_text())
        technical = workflow.technical_qc(self.manifest)
        m['retained_frames'] = 18
        self.assertEqual(quality_gate.classify(m, technical)['decision'], 'needs_review')
        m['retained_frames'] = 5
        self.assertEqual(quality_gate.classify(m, technical)['decision'], 'rejected')

    def test_zerith_21d_layout_includes_waist_head_and_excludes_base(self):
        config = json.loads((Path(__file__).parent / 'configs/zerith_h1_139.sample.json').read_text())
        mapping = config['mapping']
        mapping.update(timestamp='t', timestamp_unit='s', cameras={'front': 'rgb'})
        with h5py.File(self.source, 'a') as h:
            for prefix, offset in [('observation/state', 0.), ('action', .25)]:
                for group, lo, hi in [('arm', 0, 14), ('effector', 14, 16), ('waist', 16, 19), ('head', 19, 21)]:
                    h[prefix + '/' + group + '/position'] = np.tile(np.arange(lo, hi) + offset, (20, 1))
                h[prefix + '/base/velocity'] = np.full((20, 2), 999.)
        episode = ops.load_episode(self.source, mapping)
        self.assertEqual(episode.state.shape, (20, 21))
        self.assertEqual(episode.action.shape, (20, 21))
        np.testing.assert_array_equal(episode.state[0], np.arange(21))
        np.testing.assert_array_equal(episode.action[0], np.arange(21) + .25)
        self.assertFalse(any('base' in name for name in mapping['state_names']))


if __name__ == '__main__':
    unittest.main()
