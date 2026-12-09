import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import h5py
import numpy as np

import batch
import quality_gate
import robot_data_ops as ops


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = self.root / 'input'; self.inputs.mkdir()
        self.output = self.root / 'output'
        self.config = self.root / 'config.json'
        self.base = dict(mapping=dict(timestamp='t', timestamp_unit='s', state='q', action='u',
            cameras={'front': 'rgb'}, aligned=True, action_semantics='absolute_joint_position',
            task='must_not_be_reused_for_all_tasks', robot_type='fixture'),
            operators=[dict(name='finite')], export=dict(fps=10, timestamp_tolerance_s=.002))
        self.config.write_text(json.dumps(self.base))
        self.first = self.write('task-a/episode.h5', 'pick A', 1.)
        self.second = self.write('task-b/episode.h5', 'pick B', 2.)

    def tearDown(self): self.temp.cleanup()

    def write(self, name, task, offset):
        path = self.inputs / name; path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, 'w') as h:
            h.attrs['task_name'] = task
            h['t'] = np.arange(20) / 10
            h['q'] = np.full((20, 2), offset)
            h['u'] = np.full((20, 2), offset + .25)
            h['rgb'] = np.zeros((20, 3, 4, 3), np.uint8)
        return path

    def process(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return batch.process_batch(self.inputs, self.config, self.output, settle_seconds=0, **kwargs)

    def state(self): return json.loads((self.output / 'batch_state.json').read_text())

    def test_multiple_tasks_duplicate_and_bad_file_are_isolated(self):
        shutil.copyfile(self.first, self.inputs / 'zz-duplicate.h5')
        (self.inputs / 'bad.hdf5').write_bytes(b'not an HDF5 recording')
        result = self.process()
        self.assertEqual(result['counts'], {'rejected': 1, 'auto_pass': 2})
        self.assertEqual(result['duplicates'], 1)
        self.assertEqual(result['accepted_frames'], 40)
        entries = self.state()['entries'].values()
        self.assertEqual({e['task'] for e in entries if e['status'] == 'auto_pass'}, {'pick A', 'pick B'})
        self.assertEqual(json.loads((self.output / 'qc_queue.json').read_text()), [])
        self.assertTrue(self.first.exists())
        for e in entries:
            if e['status'] == 'auto_pass':
                state = json.loads((Path(e['case']) / 'workflow_state.json').read_text())
                self.assertTrue(state['defer_conversion'])

    def test_resume_reuses_completed_cleaning_and_keeps_manifests_unchanged(self):
        self.process()
        before = {k: (e['case'], ops.digest(e['manifest'])) for k, e in self.state()['entries'].items()}
        self.process()
        for key, entry in self.state()['entries'].items():
            self.assertTrue(entry['resumed_without_recleaning'])
            self.assertEqual((entry['case'], ops.digest(entry['manifest'])), before[key])
            self.assertEqual(entry['attempts'], 1)

    def test_pending_qc_blocks_the_whole_batch_before_any_conversion(self):
        self.base['routing'] = {'require_independent_sensor_timestamps': True}
        self.config.write_text(json.dumps(self.base))
        result = self.process()
        self.assertEqual(result['counts'], {'needs_review': 2})
        blocked = batch.convert_batch(self.output, self.root / 'no-executors-needed.json')
        self.assertEqual(blocked['status'], 'awaiting_qc_or_retry')
        self.assertFalse((self.output / 'exports').exists())
        ids = self.state()['active_ids']
        batch.review_batch(self.output, ids[0], 'synthetic-fixture-reviewer', 'approved',
            'Synthetic contract test, not a human decision on robot data', list(quality_gate.HUMAN_CHECKS))
        batch.review_batch(self.output, ids[1], 'synthetic-fixture-reviewer', 'rejected', 'Synthetic rejection test', [])
        state = self.state()
        self.assertEqual(state['entries'][ids[0]]['status'], 'qc_pass')
        self.assertEqual(state['entries'][ids[1]]['status'], 'rejected')
        self.assertFalse((Path(state['entries'][ids[0]]['case']) / 'exports').exists())

    def test_modified_source_creates_new_record_without_rewriting_old_case(self):
        self.process(); state = self.state()
        old = next(e for e in state['entries'].values() if e['source'] == str(self.first))
        manifest_hash = ops.digest(old['manifest'])
        with h5py.File(self.first, 'a') as h: h['u'][0] = 9
        self.process(); current = self.state()
        self.assertNotIn(old['id'], current['active_ids'])
        self.assertEqual(ops.digest(old['manifest']), manifest_hash)
        self.assertEqual(len(current['active_ids']), 2)

    def test_configuration_change_cannot_reuse_old_batch(self):
        self.process()
        self.base['mapping']['robot_type'] = 'different_robot'
        self.config.write_text(json.dumps(self.base))
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.process()

    def test_failed_episode_directories_and_partial_transfers_are_not_scanned(self):
        self.write('failed_episodes/failed.h5', 'failed', 0)
        self.write('.rsync-partial/partial.h5', 'partial', 0)
        result = self.process()
        self.assertEqual(result['unique_inputs'], 2)

    def test_interrupted_scan_cannot_be_converted_as_a_complete_batch(self):
        self.process(); state = self.state()
        state.update(scan_complete=False, stage='interrupted')
        batch.save(self.output, state)
        result = batch.convert_batch(self.output, self.root / 'no-executors-needed.json')
        self.assertEqual(result['status'], 'awaiting_processing')
        self.assertFalse((self.output / 'exports').exists())

    def test_recent_inputs_are_deferred_not_rejected(self):
        result = batch.process_batch(self.inputs, self.config, self.output, settle_seconds=60)
        self.assertEqual(result['deferred'], 2)
        self.assertEqual(result['counts'], {})
        self.assertEqual(result['status'], 'awaiting_retry')

    def test_export_reuse_checks_artifact_hashes_and_unexpected_files(self):
        path = self.root / 'dataset'; path.mkdir()
        data = path / 'data.parquet'; data.write_bytes(b'data')
        report = dict(status='passed', artifact_sha256={'data.parquet': ops.digest(data)})
        (path / 'loader_verification.json').write_text(json.dumps(report))
        self.assertTrue(batch.dataset_unchanged(path))
        (path / 'extra.parquet').write_bytes(b'extra')
        self.assertFalse(batch.dataset_unchanged(path))
        (path / 'extra.parquet').unlink()
        data.write_bytes(b'changed')
        self.assertFalse(batch.dataset_unchanged(path))

    def test_output_inside_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            batch.process_batch(self.inputs, self.config, self.inputs / 'output')

    def test_hand_labels_in_batch_summary_csv_and_resume(self):
        self.base['operators'].append(dict(name='hand_usage', mapping_evidence='synthetic mapping',
            left=dict(arm_columns=[0]), right=dict(arm_columns=[1])))
        self.config.write_text(json.dumps(self.base))
        result = self.process()
        self.assertEqual(result['hand_usage_counts'], {'unknown':2})
        self.assertIn('hand_usage', (self.output/'records.csv').read_text(encoding='utf-8-sig'))
        self.assertEqual(self.process()['hand_usage_counts'], {'unknown':2})


if __name__ == '__main__': unittest.main()
