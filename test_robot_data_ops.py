import json
import io
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from PIL import Image

import robot_data_ops as ops


CHECKS = ["video", "alignment", "events", "action_semantics", "task_outcome"]


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "raw.h5"
        self.config = {
            "mapping": {"timestamp": "t", "timestamp_unit": "s", "state": "q", "action": "u",
                        "aligned": True, "action_semantics": "absolute_joint_position",
                        "cameras": {"front": "rgb"}, "task": "test", "robot_type": "test"},
            "operators": [{"name": "finite"}], "min_segment_frames": 2,
            "export": {"fps": 10, "timestamp_tolerance_s": .002}}
        self.write(np.arange(40) / 10)

    def tearDown(self):
        self.temp.cleanup()

    def write(self, t, state=None, action=None, protected=None):
        n = len(t)
        q = np.column_stack([np.arange(n) * .01, np.zeros(n)]) if state is None else state
        with h5py.File(self.source, "w") as h:
            h["t"] = t
            h["q"] = q
            h["u"] = q if action is None else action
            h["rgb"] = np.zeros((n, 3, 4, 3), np.uint8)
            if protected is not None:
                h["protected"] = protected

    def process(self):
        return ops.process(self.source, self.config, self.root / "clean")

    def test_nan_excluded_without_bridging_and_raw_unchanged(self):
        q = np.zeros((40, 2))
        q[20, 0] = np.nan
        self.write(np.arange(40) / 10, q)
        original = ops.digest(self.source)
        m = self.process()
        self.assertEqual([(s["start"], s["stop"]) for s in m["segments"]], [(0, 20), (21, 40)])
        self.assertEqual(ops.digest(self.source), original)
        with h5py.File(self.root / "clean" / m["segments"][1]["file"]) as h:
            np.testing.assert_array_equal(h["source_index"][:], np.arange(21, 40))
            self.assertEqual(len(h["images/front"]), 19)

    def test_jump_splits_both_sides_of_single_spike(self):
        q = np.zeros((40, 2)); q[20, 0] = 10
        self.write(np.arange(40) / 10, q)
        self.config["operators"].append({"name": "jump", "field": "state", "max_rate": 2})
        m = self.process()
        self.assertEqual([(s["start"], s["stop"]) for s in m["segments"]], [(0, 20), (21, 40)])
        self.assertEqual(sum(e["operator"] == "jump" for e in m["events"]), 2)

    def test_gap_splits_preserving_original_time(self):
        t = np.arange(40) / 10; t[20:] += 2
        self.write(t)
        self.config["operators"].append({"name": "time_gap", "max_gap_s": .2})
        m = self.process()
        self.assertEqual(len(m["segments"]), 2)
        with h5py.File(self.root / "clean/segment_0001.h5") as h:
            self.assertEqual(h["timestamp"][0], 4)

    def idle(self, trim):
        self.config["operators"].append({"name": "idle", "state_rate": .005,
            "action_rate": .005, "min_duration_s": .5, "trim_edges": trim, "padding_s": .1})

    def test_all_idle_default_is_review_only(self):
        self.write(np.arange(40) / 10, np.zeros((40, 2)))
        self.idle(False)
        m = self.process()
        self.assertEqual(m["retained_frames"], 40)
        self.assertEqual(m["events"][0]["disposition"], "review")

    def test_all_idle_explicit_trim_excludes_episode(self):
        self.write(np.arange(40) / 10, np.zeros((40, 2)))
        self.idle(True)
        self.assertEqual(self.process()["segments"], [])

    def test_middle_hold_and_protected_edge_are_retained(self):
        q = np.r_[np.zeros(10), np.arange(10) * .1, np.ones(10) * .9, .9 + np.arange(10) * .1]
        state = np.column_stack([q, np.zeros(40)])
        protected = np.zeros(40, bool); protected[:10] = True
        self.write(np.arange(40) / 10, state, protected=protected)
        self.config["mapping"]["protected"] = "protected"
        self.idle(True)
        m = self.process()
        self.assertEqual(m["retained_frames"], 40)
        self.assertTrue(any(e["operator"] == "idle" and e["start"] > 0 for e in m["events"]))

    def test_gripper_excluded_and_contact_guarded_during_smoothing(self):
        n = 100; t = np.arange(n) / 10
        action = np.column_stack([.1 * np.sin(np.arange(n) * 2), (np.arange(n) >= 50).astype(float)])
        protected = np.zeros(n, bool); protected[50] = True
        self.write(t, action=action, protected=protected)
        self.config["mapping"]["protected"] = "protected"
        self.config["operators"].append({"name": "smooth", "columns": [0], "window": 9, "polyorder": 2, "max_change": .3})
        self.process()
        with h5py.File(self.root / "clean/segment_0000.h5") as h:
            np.testing.assert_array_equal(h["action"][:, 1], action[:, 1])
            np.testing.assert_allclose(h["action"][46:55, 0], action[46:55, 0], atol=1e-8)
            self.assertLess(np.std(h["action"][:40, 0]), np.std(action[:40, 0]))

    def test_timestamp_reversal_is_not_silently_sorted(self):
        t = np.arange(40) / 10; t[20] = t[19]
        self.write(t)
        with self.assertRaisesRegex(ValueError, "repeat"):
            self.process()

    def test_epoch_nanoseconds_preserve_small_differences(self):
        self.write(np.int64(1700000000000000000) + np.arange(40, dtype=np.int64) * 10)
        self.config["mapping"]["timestamp_unit"] = "ns"
        e = ops.load_episode(self.source, self.config["mapping"])
        np.testing.assert_allclose(np.diff(e.t), 1e-8)

    def test_time_grid_splits_accumulated_drift_without_moving_samples(self):
        t = np.arange(40) * .1005
        self.write(t)
        self.config['operators'].append({'name': 'time_grid', 'fps': 10, 'max_error_s': .0021})
        m = self.process()
        self.assertTrue(any(e['operator'] == 'time_grid' for e in m['events']))
        self.assertEqual(m['retained_frames'], 40)
        for segment in m['segments']:
            with h5py.File(self.root / 'clean' / segment['file']) as h:
                idx = h['source_index'][:]
                np.testing.assert_array_equal(h['timestamp'][:], t[idx])
                self.assertLessEqual(float(np.max(np.abs((t[idx] - t[idx[0]]) - np.arange(len(idx)) / 10))), .0021)

    def test_missing_actions_never_fall_back_to_observations(self):
        self.config["mapping"]["action"] = "absent"
        with self.assertRaises(KeyError):
            self.process()

    def test_unaligned_camera_lengths_rejected(self):
        with h5py.File(self.source, "a") as h:
            del h["rgb"]
            h["rgb"] = np.zeros((39, 3, 4, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.process()

    def test_qc_requires_human_checklist_and_no_overwrite(self):
        self.process()
        path = self.root / "clean/manifest.json"
        decision = self.root / "review.json"
        with self.assertRaisesRegex(ValueError, "five"):
            ops.review(path, decision, "human", "approved", "reviewed", [])
        ops.review(path, decision, "human", "approved", "reviewed", CHECKS)
        with self.assertRaises(FileExistsError):
            ops.review(path, decision, "human", "rejected", "changed mind", [])

    def test_segment_change_invalidates_review(self):
        self.process()
        with h5py.File(self.root / "clean/segment_0000.h5", "a") as h:
            h["action"][0] = 5
        with self.assertRaisesRegex(ValueError, "changed"):
            ops.verify_manifest(self.root / "clean/manifest.json")

    def test_config_change_invalidates_export_approval(self):
        self.process()
        path = self.root / "clean/manifest.json"; decision = self.root / "review.json"
        ops.review(path, decision, "human", "approved", "reviewed", CHECKS)
        m = json.loads(path.read_text()); m["config"]["mapping"]["task"] = "changed"
        path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, "human approval"):
            ops.export_lerobot(path, decision, self.root / "export", "local/test", "openpi-v21")

    def test_irregular_timeline_rejected_before_training_writer(self):
        t = np.arange(40) / 10; t[20:] += .02
        self.write(t); self.process()
        path = self.root / "clean/manifest.json"; decision = self.root / "review.json"
        ops.review(path, decision, "human", "approved", "reviewed", CHECKS)
        with self.assertRaisesRegex(ValueError, "Rejected|timeline"):
            ops.export_lerobot(path, decision, self.root / "export", "local/test", "openpi-v21")

    def test_output_cannot_overwrite_raw(self):
        with self.assertRaises(FileExistsError):
            ops.process(self.source, self.config, self.source)

    def test_manual_qc_exclusion_creates_two_separate_segments(self):
        self.config["operators"].append({"name": "manual_exclude", "ranges": [
            {"start": 10, "stop": 20, "reason": "reviewer: wrong manipulation"}]})
        m = self.process()
        self.assertEqual([(s["start"], s["stop"]) for s in m["segments"]], [(0, 10), (20, 40)])

    def test_joint_limits_exclude_invalid_state(self):
        q = np.zeros((40, 2)); q[15:20, 1] = 3
        self.write(np.arange(40) / 10, q)
        self.config["operators"].append({"name": "limits", "field": "state", "lower": [-1, -1], "upper": [1, 1]})
        m = self.process()
        self.assertEqual(m["retained_frames"], 35)

    def test_jitter_flags_oscillation_without_modifying_labels(self):
        q = np.column_stack([.1 * (-1.) ** np.arange(40), np.zeros(40)])
        self.write(np.arange(40) / 10, q)
        self.config["operators"].append({"name": "jitter", "columns": [0], "window": 9,
            "polyorder": 2, "residual_threshold": .03})
        m = self.process()
        self.assertTrue(any(e["operator"] == "jitter" for e in m["events"]))
        with h5py.File(self.root / "clean/segment_0000.h5") as h:
            np.testing.assert_allclose(h["action"][:], q)

    def jpeg_camera(self, corrupt=None):
        pixels = np.zeros((3, 4, 3), np.uint8)
        pixels[:, :, 0] = 200
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG")
        with h5py.File(self.source, "a") as h:
            ds = h.create_dataset("jpeg", (40,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for i in range(40):
                payload = b"broken" if i == corrupt else buffer.getvalue()
                ds[i] = np.frombuffer(payload, np.uint8)
        self.config["mapping"]["cameras"] = {"front": {"path": "jpeg", "encoding": "jpeg", "shape": [3, 4, 3]}}
        self.config["operators"].insert(1, {"name": "image_valid"})

    def test_jpeg_decodes_all_frames_as_rgb(self):
        self.jpeg_camera()
        m = self.process()
        self.assertEqual(m["metrics"]["invalid_image_frames"], 0)
        with h5py.File(self.root / "clean/segment_0000.h5") as h:
            self.assertEqual(h["images/front"].shape, (40, 3, 4, 3))
            self.assertEqual(h["images/front"].dtype, np.uint8)
            self.assertGreater(int(h["images/front"][0, 0, 0, 0]), 180)

    def test_bad_jpeg_is_excluded_and_splits_all_streams(self):
        self.jpeg_camera(corrupt=20)
        m = self.process()
        self.assertEqual(m["metrics"]["invalid_image_frames"], 1)
        self.assertEqual([(s["start"], s["stop"]) for s in m["segments"]], [(0, 20), (21, 40)])

    def test_concatenation_preserves_explicit_field_order(self):
        with h5py.File(self.source, "a") as h:
            h["grip"] = np.full((40, 1), 7.)
        self.config["mapping"]["state"] = ["grip", "q"]
        e = ops.load_episode(self.source, self.config["mapping"])
        self.assertEqual(e.state.shape, (40, 3))
        np.testing.assert_array_equal(e.state[:, 0], np.full(40, 7.))
        np.testing.assert_allclose(e.state[:, 1], np.arange(40) * .01)

    def test_actual_time_polynomial_handles_irregular_sampling(self):
        t = np.cumsum(np.r_[0, np.tile([.08, .12, .1], 13)])
        q = np.column_stack([t ** 2, np.ones(40)])
        self.write(t, q)
        self.config["operators"].append({"name": "jitter", "columns": [0], "method": "local_polynomial",
            "window": 9, "polyorder": 2, "residual_threshold": 1e-6})
        m = self.process()
        self.assertFalse(any(e["operator"] == "jitter" for e in m["events"]))

    def test_savgol_still_rejects_irregular_sampling(self):
        t = np.cumsum(np.r_[0, np.tile([.08, .12, .1], 13)])
        self.write(t)
        self.config["operators"].append({"name": "jitter", "window": 9,
            "polyorder": 2, "residual_threshold": .1})
        with self.assertRaisesRegex(ValueError, "uniform"):
            self.process()

    def test_explicit_gripper_changes_protect_both_sides(self):
        with h5py.File(self.source, "a") as h:
            h["grip"] = (np.arange(40) >= 20).astype(float)[:, None]
        self.config["mapping"]["protect_changes"] = [{"path": "grip", "threshold": .1}]
        e = ops.load_episode(self.source, self.config["mapping"])
        np.testing.assert_array_equal(np.flatnonzero(e.protected), [19, 20])


if __name__ == "__main__":
    unittest.main()
