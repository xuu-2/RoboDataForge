"""Check a processed real sample against its immutable source; never approve QC."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import robot_data_ops as ops


def validate(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    m = ops.verify_manifest(manifest_path)
    config = m['config']
    mapping = config['mapping']
    if ops.digest(m['source']) != m['source_sha256']:
        raise ValueError('Source file changed')
    smooth = [s for s in config['operators'] if s['name'] == 'smooth']
    continuous = set(i for spec in smooth for i in spec['columns'])
    retained = []
    image_comparisons = 0
    max_action_change = 0.
    segments = []
    with h5py.File(m['source'], 'r') as raw:
        def signals(paths):
            paths = [paths] if isinstance(paths, str) else paths
            return np.concatenate([raw[p][:] for p in paths], axis=1)
        state, action = signals(mapping['state']), signals(mapping['action'])
        t = raw[mapping['timestamp']][:]
        scales = {'s': 1., 'ms': .001, 'us': 1e-6, 'ns': 1e-9}
        if t.dtype.kind in 'iu':
            t = np.asarray([float(int(v) - int(t[0])) for v in t]) * scales[mapping['timestamp_unit']]
        else:
            t = (t - t[0]) * scales[mapping['timestamp_unit']]
        unchanged = sorted(set(range(action.shape[1])) - continuous)
        protected = np.zeros(len(t), bool)
        if mapping.get('protected'):
            protected |= raw[mapping['protected']][:].astype(bool)
        for spec in mapping.get('protect_changes', []):
            a = raw[spec['path']][:]
            edge = np.any(np.abs(np.diff(a, axis=0)) > spec['threshold'], axis=1)
            protected[:-1] |= edge
            protected[1:] |= edge
        guard = protected.copy()
        for spec in smooth:
            guard |= np.convolve(protected.astype(int), np.ones(spec.get('window', 9), int), mode='same') > 0
        for segment in m['segments']:
            with h5py.File(manifest_path.parent / segment['file'], 'r') as h:
                idx = h['source_index'][:]
                np.testing.assert_array_equal(idx, np.arange(segment['start'], segment['stop']))
                np.testing.assert_array_equal(h['state'][:], state[idx].astype(np.float32))
                np.testing.assert_allclose(h['timestamp'][:], t[idx], rtol=0, atol=1e-12)
                actions = h['action'][:]
                np.testing.assert_array_equal(actions[:, unchanged], action[idx][:, unchanged].astype(np.float32))
                if np.any(guard[idx]):
                    np.testing.assert_array_equal(actions[guard[idx]], action[idx][guard[idx]].astype(np.float32))
                max_action_change = max(max_action_change, float(np.max(np.abs(actions - action[idx]))))
                for name, spec in mapping.get('cameras', {}).items():
                    spec = {'path': spec, 'encoding': 'rgb'} if isinstance(spec, str) else spec
                    images = h['images'][name]
                    assert images.shape[0] == len(idx) and images.dtype == np.uint8
                    for j in sorted({0, len(idx) // 2, len(idx) - 1}):
                        value = raw[spec['path']][idx[j]]
                        if spec.get('encoding') == 'jpeg':
                            payload = value if isinstance(value, bytes) else value.tobytes()
                            with Image.open(io.BytesIO(payload)) as image:
                                value = np.asarray(image.convert('RGB'))
                        np.testing.assert_array_equal(images[j], value)
                        image_comparisons += 1
                grid = np.arange(len(idx)) / config['export']['fps']
                segments.append(dict(file=segment['file'], frames=len(idx),
                    max_grid_error_s=float(np.max(np.abs((t[idx] - t[idx[0]]) - grid)))))
                retained.extend(idx.tolist())
    assert len(retained) == m['retained_frames'] and len(set(retained)) == len(retained)
    assert m['qc_status'] in ('unclassified', 'pending_review')
    pending = manifest_path.parent / 'pending-decision-test.json'
    ops.json_write(pending, dict(schema='robot-qc-decision/1', decision='pending_review'))
    blocked = manifest_path.parent / 'export_should_be_blocked'
    try:
        ops.export_lerobot(manifest_path, pending, blocked, 'local/validation', 'openpi-v21')
    except ValueError as error:
        assert 'human approval' in str(error)
    else:
        raise AssertionError('Unreviewed data was allowed to export')
    assert not blocked.exists()
    result = dict(status='passed', source_sha256=m['source_sha256'], source_unchanged=True,
                  source_frames=m['source_frames'], retained_frames=len(retained),
                  state_dim=state.shape[1], action_dim=action.shape[1], segments=segments,
                  event_counts=dict(Counter(e['operator'] for e in m['events'])),
                  sampled_rgb_comparisons=image_comparisons,
                  max_action_change=max_action_change, discrete_actions_preserved=True,
                  protected_neighborhoods_preserved=True, candidate_initial_qc_status=m['qc_status'],
                  unreviewed_export_blocked=True, timing=m['metrics']['timing'])
    ops.json_write(manifest_path.parent / 'validation.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest')
    args = parser.parse_args()
    print(json.dumps(validate(args.manifest), indent=2))
