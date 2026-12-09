"""Offline robot data operators. One aligned HDF5 file = one source episode.

No robot connections, no implicit timestamp units or action inference.
Run `python robot_data_ops.py --help` for the CLI.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
from pathlib import Path
import re
from typing import Callable

import h5py
import numpy as np
from PIL import Image
from scipy.signal import savgol_filter

VERSION = "0.5.0"
OPERATORS: dict[str, Callable] = {}


def operator(name):
    def register(fn):
        OPERATORS[name] = fn
        return fn
    return register


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, value):
    # Exclusive creation: never overwrite an input, report, or human decision.
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


@dataclass
class Episode:
    t: np.ndarray
    state: np.ndarray
    action: np.ndarray
    protected: np.ndarray
    image_valid: np.ndarray | None = None
    image_errors: list = field(default_factory=list)


def read_signal(h, paths, frames, name):
    """Concatenate explicitly ordered source signals; never infer action labels."""
    paths = [paths] if isinstance(paths, str) else paths
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
        raise ValueError(f"{name}: expected dataset path or ordered list of paths")
    parts = []
    for path in paths:
        a = np.asarray(h[path], dtype=np.float64)
        if a.ndim != 2 or a.shape[0] != frames or not a.shape[1]:
            raise ValueError(f"{name}: {path} must be aligned T x D")
        parts.append(a)
    return np.concatenate(parts, axis=1)


def camera_layout(h, spec, frames):
    spec = {"path": spec, "encoding": "rgb"} if isinstance(spec, str) else spec
    encoding = spec.get("encoding", "rgb")
    ds = h[spec["path"]]
    if encoding == "rgb":
        if ds.ndim != 4 or ds.shape[0] != frames or ds.shape[-1] != 3 or ds.dtype != np.uint8:
            raise ValueError(f"{ds.name}: expected aligned uint8 T,H,W,3 RGB")
        shape = tuple(ds.shape[1:])
    elif encoding == "jpeg":
        shape = tuple(spec.get("shape", ()))
        if (ds.ndim != 1 or len(ds) != frames or len(shape) != 3 or shape[-1] != 3
                or any(type(i) is not int or i <= 0 for i in shape)):
            raise ValueError(f"{ds.name}: JPEG requires T encoded frames and explicit [H,W,3] shape")
    else:
        raise ValueError(f"unsupported image encoding: {encoding}")
    return ds, shape, encoding


def camera_frame(ds, index, shape, encoding):
    if encoding == "rgb":
        return ds[index]
    payload = ds[index]
    if isinstance(payload, (bytes, np.bytes_)):
        payload = bytes(payload)
    elif isinstance(payload, np.ndarray) and payload.dtype == np.uint8 and payload.ndim == 1:
        payload = payload.tobytes()
    else:
        raise ValueError("JPEG payload must be bytes or a 1-D uint8 array")
    with Image.open(io.BytesIO(payload)) as image:
        if image.format != "JPEG":
            raise ValueError("camera encoding declares JPEG but frame is not JPEG")
        if (image.height, image.width, 3) != shape:
            raise ValueError("decoded image dimensions differ from declared shape")
        return np.asarray(image.convert("RGB")).copy()


@dataclass
class Context:
    episode: Episode
    valid: np.ndarray = field(init=False)
    cut_before: np.ndarray = field(init=False)
    events: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        self.valid = np.ones(len(self.episode.t), dtype=bool)
        self.cut_before = np.zeros(len(self.episode.t), dtype=bool)
        self.cut_before[0] = True

    def spans(self):
        starts = np.flatnonzero(self.valid & (self.cut_before | ~np.r_[False, self.valid[:-1]]))
        stops = np.flatnonzero(self.valid & (np.r_[self.cut_before[1:], True] | ~np.r_[self.valid[1:], False])) + 1
        return list(zip(starts, stops))

    def flag(self, name, start, stop, disposition, **details):
        self.events.append(dict(operator=name, start=int(start), stop=int(stop),
                                start_s=float(self.episode.t[start]),
                                end_s=float(self.episode.t[stop - 1]),
                                disposition=disposition, **details))


def positive(value, name):
    a = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return a


def threshold(value, dims, name):
    a = positive(value, name)
    if a.ndim == 0:
        a = np.repeat(a, dims)
    if a.shape != (dims,):
        raise ValueError(f"{name}: expected scalar or {dims} thresholds")
    return a


def selected(ctx, spec):
    if spec.get("field", "action") not in ("state", "action"):
        raise ValueError("field must be state or action")
    a = getattr(ctx.episode, spec.get("field", "action"))
    cols = spec.get("columns", list(range(a.shape[1])))
    if not cols or len(set(cols)) != len(cols) or any(type(i) is not int or not 0 <= i < a.shape[1] for i in cols):
        raise ValueError("invalid columns")
    return a, cols


def load_episode(source, mapping):
    if mapping.get("aligned") is not True:
        raise ValueError("Only explicitly pre-aligned streams are supported; align clocks first")
    if not mapping.get("action_semantics"):
        raise ValueError("Declare action_semantics; actions are never inferred from state")
    scales = {"s": 1., "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
    scale = scales[mapping["timestamp_unit"]]
    with h5py.File(source, "r") as h:
        raw = np.asarray(h[mapping["timestamp"]])
        if raw.ndim != 1 or len(raw) < 2 or not np.all(np.isfinite(raw)):
            raise ValueError("timestamps must be a finite 1-D array with >=2 samples")
        if np.any(raw[1:] <= raw[:-1]):
            raise ValueError("timestamps repeat or run backwards; reject instead of sorting")
        # Subtract integer epoch before conversion to avoid nanosecond float precision loss.
        t = np.asarray([float(int(v) - int(raw[0])) for v in raw]) * scale if raw.dtype.kind in "iu" else (raw - raw[0]) * scale
        if np.any(np.diff(t) <= 0):
            raise ValueError("timestamp precision is insufficient")
        state = read_signal(h, mapping["state"], len(t), "state")
        action = read_signal(h, mapping["action"], len(t), "action")
        for key, a in (("state", state), ("action", action)):
            if a.ndim != 2 or a.shape[0] != len(t) or not a.shape[1]:
                raise ValueError(f"{key} must be T x D and aligned with timestamps")
            names = mapping.get(key + "_names")
            if names is not None and (len(names) != a.shape[1] or len(set(names)) != len(names)):
                raise ValueError(f"{key}_names must match dimensions and be unique")
        protected = np.zeros(len(t), bool)
        if mapping.get("protected"):
            p = np.asarray(h[mapping["protected"]])
            if p.shape != t.shape or not np.all(np.isin(p, [0, 1])):
                raise ValueError("protected must be an aligned binary contact/event mask")
            protected = p.astype(bool)
        for change in mapping.get("protect_changes", []):
            signal = read_signal(h, change["path"], len(t), "protect_changes")
            limit = threshold(change["threshold"], signal.shape[1], "protect_changes threshold")
            edge = np.any(np.abs(np.diff(signal, axis=0)) > limit, axis=1)
            protected[:-1] |= edge
            protected[1:] |= edge
        image_valid = np.ones(len(t), bool)
        image_errors = []
        for name, spec in mapping.get("cameras", {}).items():
            if not re.fullmatch(r"[A-Za-z0-9_]+", name):
                raise ValueError("camera names must be alphanumeric/underscore")
            ds, shape, encoding = camera_layout(h, spec, len(t))
            if encoding == "jpeg":
                for i in range(len(t)):
                    try:
                        camera_frame(ds, i, shape, encoding)
                    except (ValueError, OSError) as error:
                        image_valid[i] = False
                        image_errors.append(dict(camera=name, frame=i, error=str(error)))
    return Episode(t, state, action, protected, image_valid, image_errors)


@operator("finite")
def finite(ctx, spec):
    bad = ~np.all(np.isfinite(ctx.episode.state), axis=1) | ~np.all(np.isfinite(ctx.episode.action), axis=1)
    # Also reject values that cannot be represented in the exported float32 feature.
    limit = np.finfo(np.float32).max
    bad |= np.any(np.abs(ctx.episode.state) > limit, axis=1) | np.any(np.abs(ctx.episode.action) > limit, axis=1)
    ctx.valid[bad] = False
    for a, b in runs(bad):
        ctx.flag("finite", a, b, "exclude")


@operator("image_valid")
def image_valid(ctx, spec):
    bad = ~ctx.episode.image_valid
    ctx.valid[bad] = False
    ctx.metrics["invalid_image_frames"] = int(bad.sum())
    ctx.metrics["image_decode_errors"] = ctx.episode.image_errors
    for lo, hi in runs(bad):
        ctx.flag("image_valid", lo, hi, "exclude")


@operator("time_gap")
def time_gap(ctx, spec):
    limit = float(positive(spec["max_gap_s"], "max_gap_s"))
    for i in np.flatnonzero(np.diff(ctx.episode.t) > limit) + 1:
        ctx.cut_before[i] = True
        ctx.flag("time_gap", i, i + 1, "split", gap_s=float(ctx.episode.t[i] - ctx.episode.t[i - 1]))


@operator("manual_exclude")
def manual_exclude(ctx, spec):
    """QC rework: apply explicit source-frame intervals in a NEW processing run."""
    for item in spec["ranges"]:
        lo, hi = item["start"], item["stop"]
        if (type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= len(ctx.valid)
                or not isinstance(item.get("reason"), str) or not item["reason"].strip()):
            raise ValueError("manual ranges require 0<=start<stop<=T and a reason")
        ctx.valid[lo:hi] = False
        ctx.flag("manual_exclude", lo, hi, "exclude", reason=item["reason"])


@operator("time_grid")
def time_grid(ctx, spec):
    """Split accumulated nominal-FPS drift; never interpolate or move samples."""
    fps = float(positive(spec['fps'], 'fps'))
    tolerance = float(positive(spec['max_error_s'], 'max_error_s'))
    if tolerance >= .5 / fps:
        raise ValueError('time_grid tolerance must be less than half a frame')
    for lo, hi in ctx.spans():
        anchor = lo
        for index in range(lo + 1, hi):
            error = abs((ctx.episode.t[index] - ctx.episode.t[anchor]) - (index - anchor) / fps)
            if error > tolerance:
                ctx.cut_before[index] = True
                ctx.flag('time_grid', index, index + 1, 'split', error_s=float(error))
                anchor = index


@operator("limits")
def limits(ctx, spec):
    a, cols = selected(ctx, spec)
    lower, upper = np.asarray(spec["lower"], float), np.asarray(spec["upper"], float)
    if (lower.shape != (len(cols),) or upper.shape != lower.shape
            or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)) or np.any(lower >= upper)):
        raise ValueError("limits require one finite lower<upper pair per selected dimension")
    bad = np.any((a[:, cols] < lower) | (a[:, cols] > upper), axis=1)
    ctx.valid[bad] = False
    for lo, hi in runs(bad):
        ctx.flag("limits", lo, hi, "exclude", field=spec.get("field", "action"))


@operator("jump")
def jump(ctx, spec):
    a, cols = selected(ctx, spec)
    limits = threshold(spec["max_rate"], len(cols), "max_rate")
    dt = np.diff(ctx.episode.t)
    rate = np.abs(np.diff(a[:, cols], axis=0)) / dt[:, None]
    edges = np.any(rate > limits, axis=1) & ctx.valid[:-1] & ctx.valid[1:]
    for i in np.flatnonzero(edges) + 1:
        ctx.cut_before[i] = True
        ctx.flag("jump", i, i + 1, "split", field=spec.get("field", "action"), max_rate=float(rate[i - 1].max()))


@operator("idle")
def idle(ctx, spec):
    e = ctx.episode
    minimum = float(positive(spec["min_duration_s"], "min_duration_s"))
    padding = float(spec.get("padding_s", 0.2))
    if not np.isfinite(padding) or padding < 0:
        raise ValueError("padding_s must be nonnegative")
    sl = threshold(spec["state_rate"], e.state.shape[1], "state_rate")
    al = threshold(spec["action_rate"], e.action.shape[1], "action_rate")
    # Work within existing valid segments; never turn a cut into an apparent idle interval.
    for lo, hi in ctx.spans():
        if hi - lo < 2:
            continue
        dt = np.diff(e.t[lo:hi])[:, None]
        quiet = np.all(np.abs(np.diff(e.state[lo:hi], axis=0)) / dt < sl, axis=1)
        quiet &= np.all(np.abs(np.diff(e.action[lo:hi], axis=0)) / dt < al, axis=1)
        quiet &= ~(e.protected[lo:hi - 1] | e.protected[lo + 1:hi])
        for left, right in runs(quiet):
            start, stop = lo + left, lo + right + 1
            if e.t[stop - 1] - e.t[start] < minimum:
                continue
            disposition = "review"
            # Only original episode boundaries: no automatic trimming around faults/cuts.
            if spec.get("trim_edges", False) and start == 0 and stop == len(e.t):
                ctx.valid[:] = False
                disposition = "exclude_all_idle"
            elif spec.get("trim_edges", False) and start == 0:
                end = int(np.searchsorted(e.t, e.t[stop - 1] - padding, side="left"))
                ctx.valid[start:end] = False
                disposition = "trim_start"
            elif spec.get("trim_edges", False) and stop == len(e.t):
                begin = int(np.searchsorted(e.t, e.t[start] + padding, side="right"))
                ctx.valid[begin:stop] = False
                disposition = "trim_end"
            ctx.flag("idle", start, stop, disposition)


def filter_blocks(ctx, spec):
    window, poly = spec.get("window", 9), spec.get("polyorder", 2)
    if type(window) is not int or window < 3 or window % 2 == 0 or type(poly) is not int or not 0 <= poly < window:
        raise ValueError("window must be odd >=3 and 0<=polyorder<window")
    method = spec.get("method", "savgol")
    if method not in ("savgol", "local_polynomial"):
        raise ValueError("method must be savgol or local_polynomial")
    for lo, hi in ctx.spans():
        # Guard a half-window on both sides of contact or gripper events.
        protected = ctx.episode.protected[lo:hi]
        guard = np.zeros(hi - lo, dtype=bool)
        for i in np.flatnonzero(protected):
            guard[max(0, i - window // 2):min(hi - lo, i + window // 2 + 1)] = True
        for a, b in runs(~guard):
            a, b = lo + a, lo + b
            if b - a < window:
                continue
            dt = np.diff(ctx.episode.t[a:b])
            if method == "savgol" and not np.allclose(dt, np.median(dt), rtol=0.01, atol=1e-7):
                raise ValueError("Savgol requires uniform sampling; align/resample explicitly first")
            yield a, b, window, poly


def local_trend(t, values, window, poly, method):
    if method == "savgol":
        return savgol_filter(values, window, poly, axis=0)
    result = np.empty_like(values)
    for i in range(len(t)):
        lo = max(0, min(i - window // 2, len(t) - window))
        hi = lo + window
        offset = t[lo:hi] - t[i]
        offset = offset / np.max(np.abs(offset))
        design = np.vander(offset, N=poly + 1, increasing=True)
        coefficient, _, rank, _ = np.linalg.lstsq(design, values[lo:hi], rcond=None)
        if rank != poly + 1:
            raise ValueError("local polynomial fit is rank deficient")
        result[i] = coefficient[0]
    return result


@operator("jitter")
def jitter(ctx, spec):
    a, cols = selected(ctx, spec)
    limits = threshold(spec["residual_threshold"], len(cols), "residual_threshold")
    for lo, hi, window, poly in filter_blocks(ctx, spec):
        x = a[lo:hi, cols]
        residual = x - local_trend(ctx.episode.t[lo:hi], x, window, poly, spec.get("method", "savgol"))
        for left, right in runs(np.any(np.abs(residual) > limits, axis=1)):
            ctx.flag("jitter", lo + left, lo + right, "review", field=spec.get("field", "action"))
        ctx.metrics[f"jitter_rms_{spec.get('field', 'action')}_{lo}"] = np.sqrt(np.mean(residual ** 2, axis=0)).tolist()


@operator("smooth")
def smooth(ctx, spec):
    if "columns" not in spec or spec.get("field", "action") != "action":
        raise ValueError("smooth requires explicit continuous action columns; measured state is retained")
    a, cols = selected(ctx, spec)
    for lo, hi, window, poly in filter_blocks(ctx, spec):
        before = a[lo:hi, cols].copy()
        after = local_trend(ctx.episode.t[lo:hi], before, window, poly, spec.get("method", "savgol"))
        maximum = float(np.max(np.abs(after - before)))
        if maximum > float(positive(spec["max_change"], "max_change")):
            ctx.flag("smooth", lo, hi, "skipped_large_correction", max_change=maximum)
            continue
        a[lo:hi, np.asarray(cols)] = after
        ctx.flag("smooth", lo, hi, "modified", columns=cols, max_change=maximum)


def inspect(source):
    result = []
    with h5py.File(source, "r") as h:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                result.append(dict(path="/" + name, shape=list(obj.shape), dtype=str(obj.dtype)))
        h.visititems(visit)
    return result


@operator("hand_usage")
def hand_usage(ctx, spec):
    from hand_usage import classify
    ctx.metrics['hand_usage'] = classify(ctx, spec)


def process(source, config, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    specs = config["operators"]
    if not specs or specs[0]["name"] != "finite":
        raise ValueError("finite must be the first operator")
    for spec in specs:
        if spec["name"] not in OPERATORS:
            raise ValueError(f"unknown operator: {spec['name']}")
    jpeg = any(isinstance(s, dict) and s.get("encoding") == "jpeg" for s in config["mapping"].get("cameras", {}).values())
    if jpeg and (len(specs) < 2 or specs[1]["name"] != "image_valid"):
        raise ValueError("JPEG inputs require image_valid immediately after finite")
    smooth_positions = [i for i, s in enumerate(specs) if s["name"] == "smooth"]
    if smooth_positions and any(s["name"] not in ("smooth", "hand_usage") for s in specs[smooth_positions[0]:]):
        raise ValueError("Run detection/exclusion before smooth; smooth operators must be last")
    hand_specs = [s for s in specs if s['name'] == 'hand_usage']
    if len(hand_specs) > 1 or (hand_specs and specs[-1]['name'] != 'hand_usage'):
        raise ValueError('hand_usage must occur once, last, after cleaning and smoothing')
    if any(x["name"] == "smooth" for x in specs):
        if config["mapping"]["action_semantics"] not in ("absolute_joint_position", "joint_velocity"):
            raise ValueError("Smoothing only supports explicitly declared Euclidean joint controls")
    before_hash = digest(source)
    ctx = Context(load_episode(source, config["mapping"]))
    dt = np.diff(ctx.episode.t)
    ctx.metrics["timing"] = dict(duration_s=float(ctx.episode.t[-1]),
        dt_min_s=float(dt.min()), dt_median_s=float(np.median(dt)), dt_max_s=float(dt.max()))
    ctx.metrics["protected_frames"] = int(ctx.episode.protected.sum())
    if "export" in config:
        grid = np.arange(len(ctx.episode.t)) / config["export"]["fps"]
        ctx.metrics["timing"]["max_nominal_grid_error_s"] = float(np.max(np.abs(ctx.episode.t - grid)))
    for spec in specs:
        if spec['name'] != 'hand_usage':
            OPERATORS[spec["name"]](ctx, spec)
    minimum = config.get("min_segment_frames", 2)
    if type(minimum) is not int or minimum < 2:
        raise ValueError("min_segment_frames must be integer >=2")
    for lo, hi in ctx.spans():
        if hi - lo < minimum:
            ctx.valid[lo:hi] = False
            ctx.flag('min_segment_frames', lo, hi, 'exclude_short_segment')
    if hand_specs:
        hand_usage(ctx, hand_specs[0])
    output.mkdir(parents=True, exist_ok=False)
    segments = []
    with h5py.File(source, "r") as raw:
        for lo, hi in ctx.spans():
            if hi - lo < minimum:
                ctx.flag("min_segment_frames", lo, hi, "exclude_short_segment")
                continue
            name = f"segment_{len(segments):04d}.h5"
            with h5py.File(output / name, "x") as h:
                h.attrs["schema"] = "robot-data-ops/1"
                h.attrs["source_sha256"] = before_hash
                h.attrs["task"] = config["mapping"]["task"]
                h.attrs["robot_type"] = config["mapping"]["robot_type"]
                h.attrs["action_semantics"] = config["mapping"]["action_semantics"]
                h.create_dataset("timestamp", data=ctx.episode.t[lo:hi])
                h.create_dataset("source_index", data=np.arange(lo, hi))
                h.create_dataset("state", data=ctx.episode.state[lo:hi].astype(np.float32))
                h.create_dataset("action", data=ctx.episode.action[lo:hi].astype(np.float32))
                for cam, spec in config["mapping"].get("cameras", {}).items():
                    ds, shape, encoding = camera_layout(raw, spec, len(ctx.episode.t))
                    dest = h.create_dataset("images/" + cam, shape=(hi - lo, *shape), dtype="u1", chunks=(1, *shape), compression="gzip", compression_opts=1)
                    for i in range(lo, hi):
                        dest[i - lo] = camera_frame(ds, i, shape, encoding)
            segments.append(dict(file=name, start=int(lo), stop=int(hi), sha256=digest(output / name)))
    if digest(source) != before_hash:
        raise ValueError("Source changed during processing; outputs have no valid manifest")
    manifest = dict(schema="robot-qc/1", tool_version=VERSION, source=str(source),
                    source_sha256=before_hash, config=config, source_frames=len(ctx.episode.t),
                    retained_frames=sum(x["stop"] - x["start"] for x in segments),
                    segments=segments, events=ctx.events, metrics=ctx.metrics,
                    qc_status="unclassified", created_at=datetime.now(timezone.utc).isoformat())
    json_write(output / "manifest.json", manifest)
    if hand_specs:
        json_write(output / 'hand_usage.json', ctx.metrics['hand_usage'])
    return manifest


def verify_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["schema"] != "robot-qc/1":
        raise ValueError("unsupported QC manifest")
    for segment in manifest["segments"]:
        name = segment["file"]
        if Path(name).name != name or not re.fullmatch(r"segment_\d+\.h5", name):
            raise ValueError("invalid segment path")
        if digest(path.parent / name) != segment["sha256"]:
            raise ValueError(f"segment changed: {name}; QC invalid")
    return manifest


def review(manifest_path, output, reviewer, decision, note, checklist):
    manifest = verify_manifest(manifest_path)
    required = {"video", "alignment", "events", "action_semantics", "task_outcome"}
    if not reviewer.strip() or not note.strip() or decision not in ("approved", "rejected", "needs_rework"):
        raise ValueError("reviewer, valid decision, and note are required")
    if decision == "approved" and (not manifest["segments"] or set(checklist) != required):
        raise ValueError("Approval requires segments and all five human checklist items")
    result = dict(schema="robot-qc-decision/1", manifest_sha256=digest(manifest_path),
                  reviewer=reviewer, decision=decision, note=note, checklist=checklist,
                  reviewed_at=datetime.now(timezone.utc).isoformat())
    json_write(output, result)
    path = Path(manifest_path).resolve()
    state_path = path.parent.parent / 'workflow_state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if (state_path.parent / state.get('manifest', '')).resolve() == path:
            state.update(latest_decision=str(Path(output).resolve()), human_qc_status=decision,
                         quality_status='qc_pass' if decision == 'approved' else 'rejected',
                         stage='ready_for_conversion' if decision == 'approved' else 'rejected')
            temporary = state_path.with_suffix('.review.tmp')
            temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(state_path)
    return result


def export_lerobot(manifest_path, decision_path, output, repo_id, profile, *, verification_only=False):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    m = verify_manifest(manifest_path)
    if verification_only:
        if output.parent.name != "quarantine":
            raise ValueError("Verification exports must be placed directly under a quarantine directory")
    import quality_gate
    approval_mode = quality_gate.validate_release(manifest_path, decision_path)
    if output.exists():
        raise FileExistsError(output)
    fps = m["config"]["export"]["fps"]
    if type(fps) is not int or fps <= 0:
        raise ValueError("fps must be positive integer")
    tolerance = float(positive(m["config"]["export"].get("timestamp_tolerance_s", 0.002), "timestamp_tolerance_s"))
    if tolerance >= 0.5 / fps:
        raise ValueError("tolerance must be less than half a frame")
    # Validate EVERY segment before starting a possibly expensive writer.
    signature = None
    for segment in m["segments"]:
        with h5py.File(manifest_path.parent / segment["file"], "r") as h:
            t = h["timestamp"][:]
            expected = np.arange(len(t)) / fps
            if not np.all(np.abs((t - t[0]) - expected) <= tolerance):
                raise ValueError("Not a uniform target-FPS timeline; explicit resampling required")
            sig = (h["state"].shape[1:], h["action"].shape[1:], tuple((k, h["images"][k].shape[1:]) for k in h.get("images", {})))
            if signature is not None and sig != signature:
                raise ValueError("inconsistent feature shapes")
            signature = sig
    if signature is None:
        raise ValueError("no segments")
    if profile == "openpi-v21":
        module_name, version, state_key, action_key = "lerobot.common.datasets.lerobot_dataset", "v2.1", "state", "actions"
    elif profile == "lingbot-v30":
        module_name, version, state_key, action_key = "lerobot.datasets.lerobot_dataset", "v3.0", "observation.state", "action"
    else:
        raise ValueError("unknown export profile")
    module = importlib.import_module(module_name)
    if module.CODEBASE_VERSION != version:
        raise ValueError(f"Use pinned LeRobot for {version}, got {module.CODEBASE_VERSION}")
    state_shape, action_shape, cameras = signature
    mapping = m["config"]["mapping"]
    features = {
        state_key: dict(dtype="float32", shape=state_shape, names=mapping.get("state_names")),
        action_key: dict(dtype="float32", shape=action_shape, names=mapping.get("action_names")),
        "source_frame_index": dict(dtype="int64", shape=(1,), names=["source_frame_index"]),
        "source_timestamp": dict(dtype="float64", shape=(1,), names=["source_timestamp"]),
        "source_timestamp_ns": dict(dtype="int64", shape=(1,), names=["source_timestamp_ns"]),
    }
    for camera, shape in cameras:
        features["observation.images." + camera] = dict(dtype="image", shape=shape, names=["height", "width", "channel"])
    dataset = module.LeRobotDataset.create(repo_id=repo_id, root=output, fps=fps,
                                          robot_type=mapping["robot_type"], features=features, use_videos=False)
    # On failure leave an incomplete output with no export receipt; never silently publish.
    for segment in m["segments"]:
        with h5py.File(manifest_path.parent / segment["file"], "r") as h:
            for i in range(len(h["timestamp"])):
                frame = {state_key: h["state"][i], action_key: h["action"][i], "task": mapping["task"],
                         "source_frame_index": np.asarray([h["source_index"][i]], dtype=np.int64),
                         "source_timestamp": np.asarray([h["timestamp"][i]], dtype=np.float64),
                         "source_timestamp_ns": np.asarray([round(float(h["timestamp"][i]) * 1e9)], dtype=np.int64)}
                frame.update({"observation.images." + camera: h["images"][camera][i] for camera, _ in cameras})
                dataset.add_frame(frame)
            dataset.save_episode()
    if hasattr(dataset, "finalize"):
        dataset.finalize()
    json_write(output / "qc_export_receipt.json", dict(profile=profile, manifest_sha256=digest(manifest_path),
               decision_sha256=digest(decision_path), source_segments=m["segments"],
               features=features, repo_id=repo_id, purpose="integration_test" if verification_only else "training",
               training_approved=not verification_only, approval_mode=approval_mode,
               source_timestamp_unit="relative_seconds", hand_usage=m.get('metrics', {}).get('hand_usage')))
    if verification_only:
        (output / "NOT_APPROVED_FOR_TRAINING.txt").write_text(
            "Integration-test export only; not released for training. See the quality decision for acceptance mode.\n", encoding="utf-8")


def verify_lerobot(manifest_path, output, profile):
    """Reload with the official loader and check all numeric frames and episode padding."""
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    m = verify_manifest(manifest_path)
    receipt = json.loads((output / "qc_export_receipt.json").read_text())
    if receipt["manifest_sha256"] != digest(manifest_path) or receipt["profile"] != profile:
        raise ValueError("Export receipt does not match source manifest/profile")
    if profile == "openpi-v21":
        module_name, state_key, action_key = "lerobot.common.datasets.lerobot_dataset", "state", "actions"
    else:
        module_name, state_key, action_key = "lerobot.datasets.lerobot_dataset", "observation.state", "action"
    module = importlib.import_module(module_name)
    ds = module.LeRobotDataset(repo_id=receipt["repo_id"], root=output)
    if len(ds) != m["retained_frames"] or ds.num_episodes != len(m["segments"]):
        raise ValueError("Official loader frame/episode counts differ")
    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    cursor, images_checked, boundaries = 0, 0, []
    for episode_index, segment in enumerate(m["segments"]):
        with h5py.File(manifest_path.parent / segment["file"], "r") as h:
            n = len(h["timestamp"])
            for i in range(n):
                row = ds[cursor + i]
                np.testing.assert_allclose(array(row[state_key]), h["state"][i], rtol=0, atol=0)
                np.testing.assert_allclose(array(row[action_key]), h["action"][i], rtol=0, atol=0)
                np.testing.assert_array_equal(array(row["source_frame_index"]).reshape(-1), [h["source_index"][i]])
                # HF's default torch formatter may downcast floating columns.
                # Integer nanoseconds carry the precise provenance independently.
                np.testing.assert_array_equal(array(row["source_timestamp_ns"]).reshape(-1),
                                              [round(float(h["timestamp"][i]) * 1e9)])
                np.testing.assert_allclose(array(row["source_timestamp"]).reshape(-1), [h["timestamp"][i]], rtol=0, atol=1e-6)
                if int(array(row["episode_index"]).item()) != episode_index or row["task"] != m["config"]["mapping"]["task"]:
                    raise ValueError("Task label or episode index differs")
                if i in {0, n // 2, n - 1}:
                    for camera in h.get("images", {}):
                        image = array(row["observation.images." + camera])
                        if image.shape == (3, *h["images"][camera].shape[1:3]):
                            image = np.moveaxis(image, 0, -1)
                        if np.issubdtype(image.dtype, np.floating):
                            image = np.rint(image * 255).astype(np.uint8)
                        np.testing.assert_array_equal(image, h["images"][camera][i])
                        images_checked += 1
            boundaries.append(cursor + n - 1)
            cursor += n
    fps = m["config"]["export"]["fps"]
    chunked = module.LeRobotDataset(repo_id=receipt["repo_id"], root=output,
                                   delta_timestamps={action_key: [0, 1 / fps, 2 / fps]})
    for boundary in boundaries:
        row = chunked[boundary]
        actions = array(row[action_key])
        np.testing.assert_array_equal(actions[0], actions[1])
        np.testing.assert_array_equal(actions[0], actions[2])
        np.testing.assert_array_equal(array(row[action_key + "_is_pad"]), [False, True, True])
    result = dict(status="passed", codebase_version=module.CODEBASE_VERSION, loader_file=module.__file__,
                  frames=len(ds), episodes=ds.num_episodes, numeric_frames_checked=cursor,
                  state_dim=int(ds.meta.features[state_key]['shape'][0]),
                  action_dim=int(ds.meta.features[action_key]['shape'][0]),
                  sampled_rgb_comparisons=images_checked, episode_chunk_boundaries_checked=len(boundaries),
                  exact_source_nanoseconds_checked=True,
                  purpose=receipt["purpose"], training_approved=receipt["training_approved"],
                  approval_mode=receipt.get('approval_mode'))
    json_write(output / "loader_verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("source")
    p = sub.add_parser("process")
    p.add_argument("source")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("review")
    p.add_argument("manifest")
    p.add_argument("--output", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--decision", required=True, choices=["approved", "rejected", "needs_rework"])
    p.add_argument("--note", required=True)
    p.add_argument("--checklist", nargs="+", default=[])
    p = sub.add_parser("export")
    p.add_argument("manifest")
    p.add_argument("--decision-file", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--profile", required=True, choices=["openpi-v21", "lingbot-v30"])
    p = sub.add_parser("verify-export", help="Write a quarantined integration-test dataset; never approves human QC")
    p.add_argument("manifest")
    p.add_argument("--decision-file", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--profile", required=True, choices=["openpi-v21", "lingbot-v30"])
    p = sub.add_parser("verify-loader")
    p.add_argument("manifest")
    p.add_argument("--output", required=True)
    p.add_argument("--profile", required=True, choices=["openpi-v21", "lingbot-v30"])
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect(args.source)
    elif args.command == "process":
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        result = process(args.source, config, args.output)
    elif args.command == "review":
        result = review(args.manifest, args.output, args.reviewer, args.decision, args.note, args.checklist)
    elif args.command == "verify-export":
        export_lerobot(args.manifest, args.decision_file, args.output, args.repo_id, args.profile, verification_only=True)
        result = verify_lerobot(args.manifest, args.output, args.profile)
    elif args.command == "verify-loader":
        result = verify_lerobot(args.manifest, args.output, args.profile)
    else:
        export_lerobot(args.manifest, args.decision_file, args.output, args.repo_id, args.profile)
        result = {"output": args.output}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
