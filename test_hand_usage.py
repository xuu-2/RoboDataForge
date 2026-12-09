import copy
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

import robot_data_ops as ops
from hand_usage import classify


class HandUsageTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(61) * .05
        self.q = np.zeros((61, 6))
        self.spec = dict(name='hand_usage', mapping_evidence='synthetic known joint ordering',
                         left=dict(arm_columns=[0], gripper_columns=[2]),
                         right=dict(arm_columns=[1], gripper_columns=[3]))

    def context(self):
        return ops.Context(ops.Episode(self.t, self.q.copy(), self.q.copy(), np.zeros(61, bool)))

    def test_left_and_right_gripper_steps(self):
        for column, label in [(2, 'left'), (3, 'right')]:
            ctx = self.context(); ctx.episode.action[20:40, column] = 1
            self.assertEqual(classify(ctx, self.spec)['label'], label)

    def test_both_grippers_include_sequential_two_hand_use(self):
        ctx = self.context(); ctx.episode.action[10:25, 2] = 1; ctx.episode.action[35:50, 3] = 1
        self.assertEqual(classify(ctx, self.spec)['label'], 'bimanual')

    def test_single_arm_motion_and_shared_torso_not_counted(self):
        ctx = self.context(); ctx.episode.action[:, 1] = self.t
        ctx.episode.action[:, 4:] = 100 * self.t[:, None]
        self.assertEqual(classify(ctx, self.spec)['label'], 'right')

    def test_comparable_arm_motion_is_unknown(self):
        ctx = self.context(); ctx.episode.action[:, :2] = self.t[:, None]
        self.assertEqual(classify(ctx, self.spec)['label'], 'unknown')

    def test_gripper_with_opposite_arm_motion_is_ambiguous(self):
        ctx = self.context(); ctx.episode.action[20:40, 2] = 1; ctx.episode.action[:, 1] = self.t
        self.assertEqual(classify(ctx, self.spec)['label'], 'unknown')

    def test_stationary_and_small_jitter_are_unknown(self):
        ctx = self.context(); ctx.episode.action[:] = .001 * np.sin(np.arange(61)[:, None])
        self.assertEqual(classify(ctx, self.spec)['label'], 'unknown')

    def test_unconfirmed_mapping_is_unknown(self):
        ctx = self.context(); ctx.episode.action[20:40, 2] = 1
        self.spec.pop('mapping_evidence')
        self.assertEqual(classify(ctx, self.spec)['reason'], 'unconfirmed_left_right_mapping')

    def test_invalid_overlap_and_nonfinite_thresholds(self):
        for bad in [dict(right=dict(gripper_columns=[2])), dict(dominance_ratio=float('nan'))]:
            spec = dict(self.spec, **bad)
            with self.assertRaises(ValueError): classify(self.context(), spec)

    def test_dropped_frames_cuts_and_time_gaps_do_not_create_motion(self):
        for mode in ['dropped', 'cut', 'gap']:
            ctx = self.context(); ctx.episode.action[30:, 2] = 1
            if mode == 'dropped':ctx.valid[29:31] = False
            if mode == 'cut':ctx.cut_before[30] = True
            if mode == 'gap':ctx.episode.t[30:] += 1
            self.assertEqual(classify(ctx, self.spec)['label'], 'unknown', mode)

    def test_process_report_no_source_or_trajectory_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root/'source.h5'
            self.q[20:40, 2] = 1
            with h5py.File(source, 'w') as h:
                h['t'] = self.t; h['q'] = self.q; h['u'] = self.q
            config = dict(mapping=dict(timestamp='t', timestamp_unit='s', state='q', action='u',
                aligned=True, action_semantics='absolute_joint_position', task='fixture', robot_type='fixture'),
                operators=[dict(name='finite'), self.spec], export=dict(fps=20, timestamp_tolerance_s=.002))
            before = ops.digest(source)
            m = ops.process(source, config, root/'output')
            self.assertEqual(m['metrics']['hand_usage']['label'], 'left')
            self.assertEqual(json.loads((root/'output/hand_usage.json').read_text())['label'], 'left')
            self.assertEqual(ops.digest(source), before)
            with h5py.File(root/'output/segment_0000.h5') as h:
                np.testing.assert_array_equal(h['action'][:], self.q.astype('float32'))

    def test_short_segments_excluded_before_classification_and_last_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root/'s.h5'
            with h5py.File(source, 'w') as h:
                h['t'] = self.t; h['q'] = self.q; h['u'] = self.q
            config = dict(mapping=dict(timestamp='t', timestamp_unit='s', state='q', action='u',
                aligned=True, action_semantics='absolute_joint_position', task='fixture', robot_type='fixture'),
                operators=[dict(name='finite'), self.spec], min_segment_frames=100,
                export=dict(fps=20, timestamp_tolerance_s=.002))
            m = ops.process(source, config, root/'o')
            self.assertEqual(m['metrics']['hand_usage']['retained_frames'], 0)
            config['operators'].append(dict(name='finite'))
            with self.assertRaisesRegex(ValueError, 'last'):ops.process(source, config, root/'bad')

    def test_lightweight_audit_skips_images_and_does_not_release_training_data(self):
        from hand_usage import classify_file
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'s.h5'; self.q[20:40, 3] = 1
            with h5py.File(p, 'w') as h:
                h['t'] = self.t; h['q'] = self.q; h['u'] = self.q
            config = dict(mapping=dict(timestamp='t', timestamp_unit='s', state='q', action='u',
                aligned=True, action_semantics='absolute_joint_position', cameras={'front':'missing'}),
                operators=[dict(name='finite'), dict(name='image_valid'), self.spec])
            result = classify_file(p, config)
            self.assertEqual(result['label'], 'right')
            self.assertFalse(result['training_approved'])
            self.assertEqual(result['mode'], 'signals_only_no_image_qc')

    def test_lightweight_cli_directory_and_malformed_file(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); inputs = root/'inputs'; inputs.mkdir(); self.q[20:40, 2] = 1
            with h5py.File(inputs/'s.h5', 'w') as h:
                h['t'] = self.t; h['q'] = self.q; h['u'] = self.q
            (inputs/'bad.h5').write_bytes(b'not an HDF5')
            config = dict(mapping=dict(timestamp='t', timestamp_unit='s', state='q', action='u',
                aligned=True, action_semantics='absolute_joint_position'),
                operators=[dict(name='finite'), self.spec])
            (root/'config.json').write_text(json.dumps(config))
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('hand_usage.py')),
                '--input', str(inputs), '--config', str(root/'config.json'), '--output', str(root/'report')],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            summary = json.loads((root/'report/summary.json').read_text())
            self.assertEqual(summary['counts'], {'left':1})
            self.assertEqual(len(summary['errors']), 1)


if __name__ == '__main__':unittest.main()
