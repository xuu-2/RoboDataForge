"""Audit recorded time axes; tracking lag is diagnostic and never shifts labels."""
from __future__ import annotations
import argparse
import json
import hashlib
from pathlib import Path
import subprocess

import h5py
import numpy as np


def relative_seconds(raw, unit):
    scales = {'s': 1., 'ms': .001, 'us': 1e-6, 'ns': 1e-9}
    if raw.dtype.kind in 'iu':
        return np.asarray([float(int(v) - int(raw[0])) for v in raw]) * scales[unit]
    return (raw - raw[0]) * scales[unit]


def tracking_lags(t, state, action, columns, max_lag=6):
    dt = np.diff(t)
    good = dt < 1.5 * np.median(dt)
    sv, av = np.diff(state, axis=0) / dt[:, None], np.diff(action, axis=0) / dt[:, None]
    result = []
    for column in columns:
        scores = []
        for lag in range(-max_lag, max_lag + 1):
            if abs(lag) >= len(dt) - 4: continue
            if lag > 0:
                x, y, mask = av[:-lag, column], sv[lag:, column], good[:-lag] & good[lag:]
            elif lag < 0:
                x, y, mask = av[-lag:, column], sv[:lag, column], good[-lag:] & good[:lag]
            else:
                x, y, mask = av[:, column], sv[:, column], good
            x, y = x[mask], y[mask]
            if len(x) < 5 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or x.std() < 1e-7 or y.std() < 1e-7:
                continue
            scores.append(dict(lag_frames=lag, correlation=float(np.corrcoef(x, y)[0, 1])))
        if not scores: continue
        best = max(scores, key=lambda row: row['correlation'])
        result.append(dict(column=int(column), best_lag_frames=best['lag_frames'], correlation=best['correlation'],
            near_best_lags=[r['lag_frames'] for r in scores if r['correlation'] >= best['correlation'] - .01],
            zero_lag_correlation=next((r['correlation'] for r in scores if r['lag_frames'] == 0), None)))
    return result


def audit(source, config):
    source = Path(source).resolve()
    before = source.stat()
    mapping, fps = config['mapping'], config['export']['fps']
    with h5py.File(source, 'r') as h:
        raw = h[mapping['timestamp']][:]
        t = relative_seconds(raw, mapping['timestamp_unit'])
        if len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
            raise ValueError('Frame time axis is invalid')
        rows, clock_fields = [], []
        configured = set()
        for key in ('state', 'action'):
            value = mapping[key]
            configured.update(p.lstrip('/') for p in ([value] if isinstance(value, str) else value))
        configured.update((spec if isinstance(spec, str) else spec['path']).lstrip('/')
                          for spec in mapping.get('cameras', {}).values())
        def visit(name, obj):
            if not isinstance(obj, h5py.Dataset): return
            if name.startswith(('action/', 'observation/')) or name in configured:
                rows.append(dict(path='/' + name, frames=int(obj.shape[0]) if obj.ndim else 0,
                                 aligned=bool(obj.ndim and obj.shape[0] == len(t))))
            if 'timestamp' in name.lower() or name.startswith('timestamp/') or name == mapping['timestamp'].lstrip('/'):
                clock_fields.append('/' + name)
        h.visititems(visit)
        def signal(paths):
            paths = [paths] if isinstance(paths, str) else paths
            return np.concatenate([h[p][:] for p in paths], axis=1)
        state, action = signal(mapping['state']), signal(mapping['action'])
        columns = mapping.get('alignment_columns', list(range(min(state.shape[1], action.shape[1]))))
        lags = tracking_lags(t, state, action, columns)
    dt = np.diff(t)
    gaps = np.flatnonzero(dt > 1.5 / fps) + 1
    videos, pts_arrays = {}, []
    for camera in mapping.get('cameras', {}):
        video = source.parent / 'videos/rs' / (camera + '.mp4')
        if not video.exists():
            videos[camera] = dict(status='not_available')
            continue
        command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                   'stream=nb_frames,r_frame_rate,avg_frame_rate,duration:frame=best_effort_timestamp_time',
                   '-of', 'json', str(video)]
        try:
            response = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=30)
            data = json.loads(response.stdout)
            pts = np.asarray([float(row['best_effort_timestamp_time']) for row in data['frames']])
            pts_arrays.append(pts)
            videos[camera] = dict(status='checked', decoded_frames=len(pts), stream=data['streams'][0],
                strictly_increasing=bool(np.all(np.diff(pts) > 0)),
                max_source_timeline_error_ms=float(np.max(np.abs((pts - pts[0]) - t)) * 1000) if len(pts) == len(t) else None)
        except (FileNotFoundError, subprocess.SubprocessError, KeyError, ValueError) as error:
            videos[camera] = dict(status='unavailable', error=str(error))
    camera_pts_equal = bool(pts_arrays and len(pts_arrays) == len(mapping.get('cameras', {}))
                            and all(np.array_equal(pts_arrays[0], a) for a in pts_arrays[1:]))
    metadata_report = None
    meta = source.parent / 'episode_meta.json'
    if meta.exists() and meta.stat().st_size <= 65536 and mapping['timestamp_unit'] == 'ms':
        metadata = json.loads(meta.read_text())
        steps = metadata.get('step_index', [])
        valid = [s for s in steps if isinstance(s, dict) and all(type(s.get(k)) is int for k in
            ('start_ts', 'end_ts', 'start_frame_id', 'end_frame_id')) and s['end_frame_id'] >= s['start_frame_id'] >= 0
            and s['end_ts'] >= s['start_ts']]
        metadata_report = dict(valid_steps=len(valid), empty_or_invalid_steps_ignored=len(steps) - len(valid))
        if valid:
            metadata_report.update(start_marker_minus_first_frame_ms=float(min(s['start_ts'] for s in valid) - raw[0]),
                end_marker_minus_last_frame_ms=float(max(s['end_ts'] for s in valid) - raw[-1]))
    best = [r['best_lag_frames'] for r in lags]
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''): digest.update(chunk)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Source changed during time audit')
    return dict(schema='robot-time-audit/1', source_sha256=digest.hexdigest(), frame_count=len(t), duration_s=float(t[-1]), nominal_fps=fps,
        row_alignment='passed' if rows and all(r['aligned'] for r in rows) else 'failed', modality_rows=rows,
        timestamp_unit=mapping['timestamp_unit'], clock_fields=clock_fields,
        first_timestamp=str(raw[0]), last_timestamp=str(raw[-1]),
        physical_sensor_synchronization='not_provable_from_shared_frame_timestamp',
        monotonic=True, dt_ms_quantiles=(np.quantile(dt, [0, .5, .95, .99, 1]) * 1000).tolist(),
        gaps=[dict(frame=int(i), gap_ms=float(dt[i - 1] * 1000), time_s=float(t[i])) for i in gaps],
        videos=videos, camera_video_pts_equal=camera_pts_equal, metadata_markers=metadata_report,
        tracking=dict(sign_convention='positive lag means measured state follows earlier command',
                      median_best_lag_frames=float(np.median(best)) if best else None,
                      columns=lags, interpretation='Tracking dynamics and acquisition latency are mixed; not a clock calibration'),
        automatic_label_shift_applied=False,
        recommendation='Use HDF5 frame timestamps; split gaps; retain source indices and integer nanoseconds. Do not align via MP4 FPS or episode markers.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source'); parser.add_argument('--config', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = audit(args.source, json.loads(Path(args.config).read_text()))
    with Path(args.output).open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
