"""Merge released cases through an official LeRobot writer, with source provenance."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path

import h5py
import numpy as np

import quality_gate
import robot_data_ops as ops


def backend(profile):
    if profile == 'openpi-v21':
        name, version, state, action = 'lerobot.common.datasets.lerobot_dataset', 'v2.1', 'state', 'actions'
    elif profile == 'lingbot-v30':
        name, version, state, action = 'lerobot.datasets.lerobot_dataset', 'v3.0', 'observation.state', 'action'
    else:
        raise ValueError('Unknown export profile')
    module = importlib.import_module(name)
    if module.CODEBASE_VERSION != version:
        raise ValueError('Incorrect official LeRobot version')
    return module, state, action


def released_records(selection):
    records, signature = [], None
    for entry in selection['records']:
        path, decision = Path(entry['manifest']).resolve(), Path(entry['decision']).resolve()
        m = ops.verify_manifest(path)
        if ops.digest(path) != entry['manifest_sha256'] or ops.digest(decision) != entry['decision_sha256']:
            raise ValueError('Batch selection changed; build a new selection')
        mode = quality_gate.validate_release(path, decision)
        mapping = m['config']['mapping']
        local_signature = None
        for segment in m['segments']:
            with h5py.File(path.parent / segment['file'], 'r') as h:
                t = h['timestamp'][:]
                if np.max(np.abs((t - t[0]) - np.arange(len(t)) / m['config']['export']['fps'])) > m['config']['export']['timestamp_tolerance_s']:
                    raise ValueError('Candidate exceeds target FPS tolerance')
                current = (h['state'].shape[1:], h['action'].shape[1:],
                    tuple((k, h['images'][k].shape[1:]) for k in sorted(h.get('images', {}))))
                if local_signature is not None and current != local_signature:
                    raise ValueError('Feature shapes differ within a source')
                local_signature = current
        whole = (local_signature, m['config']['export']['fps'], mapping['robot_type'],
                 mapping['action_semantics'], mapping.get('state_names'), mapping.get('action_names'))
        if signature is not None and whole != signature:
            raise ValueError('Do not merge incompatible robots, features, action semantics, or FPS')
        signature = whole
        records.append(dict(path=path, decision=decision, manifest=m, approval_mode=mode))
    if not records: raise ValueError('No released records to convert')
    return records, signature


def export(selection_path, output, repo_id, profile):
    selection_path, output = Path(selection_path).resolve(), Path(output).resolve()
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    records, signature = released_records(selection)
    if output.exists(): raise FileExistsError(output)
    module, state_key, action_key = backend(profile)
    (state_shape, action_shape, cameras), fps, robot_type, _, state_names, action_names = signature
    features = {state_key: dict(dtype='float32', shape=state_shape, names=state_names),
        action_key: dict(dtype='float32', shape=action_shape, names=action_names)}
    for name, dtype in [('source_record_index', 'int64'), ('source_frame_index', 'int64'),
                        ('source_timestamp', 'float64'), ('source_timestamp_ns', 'int64')]:
        features[name] = dict(dtype=dtype, shape=(1,), names=[name])
    for camera, shape in cameras:
        features['observation.images.' + camera] = dict(dtype='image', shape=shape,
                                                        names=['height', 'width', 'channel'])
    ds = module.LeRobotDataset.create(repo_id=repo_id, root=output, fps=fps,
        robot_type=robot_type, features=features, use_videos=False)
    episodes = []
    for record_index, record in enumerate(records):
        m = record['manifest']
        for segment in m['segments']:
            with h5py.File(record['path'].parent / segment['file'], 'r') as h:
                for i in range(len(h['timestamp'])):
                    t = float(h['timestamp'][i])
                    frame = {state_key: h['state'][i], action_key: h['action'][i],
                        'task': m['config']['mapping']['task'],
                        'source_record_index': np.asarray([record_index], dtype=np.int64),
                        'source_frame_index': np.asarray([h['source_index'][i]], dtype=np.int64),
                        'source_timestamp': np.asarray([t], dtype=np.float64),
                        'source_timestamp_ns': np.asarray([round(t * 1e9)], dtype=np.int64)}
                    frame.update({'observation.images.' + camera: h['images'][camera][i] for camera, _ in cameras})
                    ds.add_frame(frame)
                ds.save_episode()
                episodes.append(dict(episode_index=len(episodes), source_record_index=record_index,
                    segment=segment['file'], frames=len(h['timestamp']), source_start=segment['start'],
                    source_stop=segment['stop'], task=m['config']['mapping']['task']))
    if hasattr(ds, 'finalize'): ds.finalize()
    # A concurrent rejection or file change invalidates the export before publication.
    released_records(selection)
    ops.json_write(output / 'batch_export_receipt.json', dict(schema='robot-collection-export/1',
        selection_sha256=ops.digest(selection_path), profile=profile, repo_id=repo_id, fps=fps,
        records=[dict(entry, approval_mode=r['approval_mode'], hand_usage=r['manifest'].get('metrics', {}).get('hand_usage')) for entry, r in zip(selection['records'], records)],
        episodes=episodes, frames=sum(e['frames'] for e in episodes), features=features,
        training_approved=True))
    return verify(output)


def verify(output):
    output = Path(output).resolve()
    receipt = json.loads((output / 'batch_export_receipt.json').read_text())
    records, _ = released_records(receipt)
    module, state_key, action_key = backend(receipt['profile'])
    ds = module.LeRobotDataset(repo_id=receipt['repo_id'], root=output)
    if len(ds) != receipt['frames'] or ds.num_episodes != len(receipt['episodes']):
        raise ValueError('Merged dataset frame/episode count mismatch')
    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)
    cursor, checked_images, boundaries, tasks = 0, 0, [], set()
    for episode in receipt['episodes']:
        record = records[episode['source_record_index']]
        with h5py.File(record['path'].parent / episode['segment'], 'r') as h:
            n = len(h['timestamp'])
            for i in range(n):
                row = ds[cursor + i]
                np.testing.assert_array_equal(array(row[state_key]), h['state'][i])
                np.testing.assert_array_equal(array(row[action_key]), h['action'][i])
                for name, expected in [('source_record_index', episode['source_record_index']),
                    ('source_frame_index', h['source_index'][i]),
                    ('source_timestamp_ns', round(float(h['timestamp'][i]) * 1e9)),
                    ('episode_index', episode['episode_index'])]:
                    np.testing.assert_array_equal(array(row[name]).reshape(-1), [expected])
                tolerance = np.finfo(np.float32).eps * max(1., abs(float(h['timestamp'][i])))
                np.testing.assert_allclose(array(row['source_timestamp']).reshape(-1), [h['timestamp'][i]], rtol=0, atol=tolerance)
                if row['task'] != episode['task']: raise ValueError('Task label changed during aggregation')
                tasks.add(row['task'])
                if i in {0, n // 2, n - 1}:
                    for camera in h.get('images', {}):
                        image = array(row['observation.images.' + camera])
                        if image.shape == (3, *h['images'][camera].shape[1:3]): image = np.moveaxis(image, 0, -1)
                        if np.issubdtype(image.dtype, np.floating): image = np.rint(image * 255).astype(np.uint8)
                        np.testing.assert_array_equal(image, h['images'][camera][i])
                        checked_images += 1
            boundaries.append(cursor + n - 1)
            cursor += n
    fps = receipt['fps']
    chunked = module.LeRobotDataset(repo_id=receipt['repo_id'], root=output,
        delta_timestamps={action_key: [0, 1 / fps, 2 / fps]})
    for boundary in boundaries:
        row = chunked[boundary]
        actions = array(row[action_key])
        np.testing.assert_array_equal(actions[0], actions[1])
        np.testing.assert_array_equal(actions[0], actions[2])
        np.testing.assert_array_equal(array(row[action_key + '_is_pad']), [False, True, True])
    result = dict(status='passed', codebase_version=module.CODEBASE_VERSION, loader_file=module.__file__,
        frames=len(ds), episodes=ds.num_episodes, source_records=len(records), tasks=sorted(tasks),
        state_dim=int(ds.meta.features[state_key]['shape'][0]), action_dim=int(ds.meta.features[action_key]['shape'][0]),
        numeric_frames_checked=cursor, sampled_rgb_comparisons=checked_images,
        episode_chunk_boundaries_checked=len(boundaries), exact_source_nanoseconds_checked=True,
        training_approved=True)
    result['artifact_sha256'] = {p.relative_to(output).as_posix(): ops.digest(p)
        for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'loader_verification.json'}
    ops.json_write(output / 'loader_verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--repo-id', required=True); parser.add_argument('--profile', required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.selection, args.output, args.repo_id, args.profile), indent=2))
