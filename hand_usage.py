"""Conservative rule-based hand-use inference; never changes trajectories."""
import numpy as np

LABELS = ('left', 'right', 'bimanual', 'unknown')


def classify(ctx, spec, mask=None):
    e = ctx.episode
    valid = ctx.valid.copy() if mask is None else ctx.valid & mask
    field = spec.get('field', 'action')
    if field not in ('state', 'action'):
        raise ValueError('hand_usage field must be state or action')
    data = getattr(e, field)
    min_duration = float(spec.get('min_active_s', .2))
    dominance = float(spec.get('dominance_ratio', 3.))
    max_gap = float(spec.get('max_gap_s', .1))
    if not np.isfinite([min_duration, dominance, max_gap]).all() or min_duration <= 0 or dominance <= 1 or max_gap <= 0:
        raise ValueError('Invalid hand_usage duration, dominance or gap threshold')
    used = set()
    sides = {}
    for name in ('left', 'right'):
        side = spec.get(name)
        if not isinstance(side, dict):
            raise ValueError('hand_usage requires explicit left and right mappings')
        result = {}
        for kind in ('arm', 'gripper'):
            columns = side.get(kind + '_columns', [])
            if not isinstance(columns, list) or any(type(c) is not int or not 0 <= c < data.shape[1] for c in columns):
                raise ValueError('Invalid hand_usage columns')
            if len(set(columns)) != len(columns) or used.intersection(columns):
                raise ValueError('hand_usage mappings must not overlap')
            used.update(columns)
            excursion = np.asarray(side.get(kind + '_excursion', .15 if kind == 'arm' else .1), float)
            rate = np.asarray(side.get(kind + '_rate', .02), float)
            for value in (excursion, rate):
                if value.ndim > 1 or (value.ndim == 1 and value.shape != (len(columns),)) or not np.isfinite(value).all() or (value <= 0).any():
                    raise ValueError('hand_usage thresholds must be positive scalars or match columns')
            peak = np.zeros(len(columns))
            active_s = 0.
            total_s = 0.
            for lo, hi in ctx.spans():
                for start, stop in _runs(valid[lo:hi]):
                    start, stop = lo + start, lo + stop
                    # A gap is not evidence of hand motion, even without time_gap configured.
                    breaks = np.r_[start, np.flatnonzero(np.diff(e.t[start:stop]) > max_gap) + start + 1, stop]
                    for a, b in zip(breaks[:-1], breaks[1:]):
                        if b - a < 2 or not columns:
                            continue
                        x = data[a:b, columns]
                        dt = np.diff(e.t[a:b])
                        if not np.isfinite(x).all():
                            raise ValueError('hand_usage requires finite valid signals')
                        peak = np.maximum(peak, np.quantile(x, .95, axis=0) - np.quantile(x, .05, axis=0))
                        moving = np.any(np.abs(np.diff(x, axis=0)) / dt[:, None] >= rate, axis=1)
                        active_s += float(dt[moving].sum())
                        total_s += float(dt.sum())
            # A discrete gripper transition need not spend .2 s in motion.
            duration = total_s if kind == 'gripper' else active_s
            active = bool(columns and np.any(peak >= excursion) and duration >= min_duration)
            result[kind] = dict(columns=columns, robust_excursion=peak.tolist(), active_s=active_s,
                                observed_s=total_s, active=active)
        if not side.get('arm_columns') and not side.get('gripper_columns'):
            raise ValueError('Each hand needs an arm or gripper mapping')
        sides[name] = result
    label, evidence, strength = 'unknown', 'insufficient_activity', 'none'
    left, right = sides['left'], sides['right']
    lg, rg = left['gripper']['active'], right['gripper']['active']
    la, ra = left['arm']['active'], right['arm']['active']
    if not isinstance(spec.get('mapping_evidence'), str) or not spec['mapping_evidence'].strip():
        evidence = 'unconfirmed_left_right_mapping'
    elif lg and rg:
        label, evidence, strength = 'bimanual', 'both_grippers_active', 'strong'
    elif lg or rg:
        other_arm = right['arm'] if lg else left['arm']
        if other_arm['active']:
            evidence = 'one_gripper_active_but_opposite_arm_also_active'
        else:
            label, evidence, strength = ('left' if lg else 'right'), 'one_gripper_active', 'moderate'
    elif la != ra:
        label, evidence, strength = ('left' if la else 'right'), 'one_arm_active', 'moderate'
    elif la and ra:
        l, r = left['arm']['active_s'], right['arm']['active_s']
        if max(l, r) >= dominance * min(l, r):
            label, evidence, strength = ('left' if l > r else 'right'), 'dominant_arm_duration', 'weak'
        else:
            evidence = 'both_arms_move_without_clear_task_hand_evidence'
    return dict(schema='robot-hand-usage/1', label=label, evidence_strength=strength, reason=evidence,
                method='signal_rules', field=field, mapping_evidence=spec.get('mapping_evidence'),
                retained_frames=int(valid.sum()), sides=sides,
                scope='inferred task hand; not a semantic success or grasp verification',
                limitations=['No visual grasp inference', 'An unchanged gripper can still be holding an object'] +
                    (['Arm mapping is incomplete; label is based on gripper activity']
                     if not spec['left'].get('arm_columns') or not spec['right'].get('arm_columns') else []))


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def classify_file(source, config):
    """Lightweight signal audit. No image QC, candidates or training release."""
    import copy
    from pathlib import Path
    import robot_data_ops as ops
    source = Path(source).resolve()
    before = source.stat()
    specs = config['operators']
    hand = [s for s in specs if s['name'] == 'hand_usage']
    if len(hand) != 1 or specs[-1]['name'] != 'hand_usage' or specs[0]['name'] != 'finite':
        raise ValueError('Expected finite first and one hand_usage last')
    mapping = copy.deepcopy(config['mapping']); mapping['cameras'] = {}
    ctx = ops.Context(ops.load_episode(source, mapping))
    for spec in specs:
        if spec['name'] not in ('image_valid', 'hand_usage'):
            ops.OPERATORS[spec['name']](ctx, spec)
    minimum = config.get('min_segment_frames', 2)
    if type(minimum) is not int or minimum < 2:
        raise ValueError('min_segment_frames must be integer >=2')
    for lo, hi in ctx.spans():
        if hi - lo < minimum: ctx.valid[lo:hi] = False
    result = classify(ctx, hand[0])
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Source changed during hand classification')
    result.update(source=str(source), source_bytes=after.st_size, source_mtime_ns=after.st_mtime_ns,
                  mode='signals_only_no_image_qc', training_approved=False)
    return result


def main():
    import argparse
    from collections import Counter
    import csv
    import json
    import os
    from pathlib import Path
    import robot_data_ops as ops
    parser = argparse.ArgumentParser(description='Signal-only hand labels; no image QC or dataset conversion')
    parser.add_argument('--input', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, output = Path(args.input).resolve(), Path(args.output).resolve()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if not source.exists(): parser.error('Input does not exist')
    if output == source or source in output.parents: parser.error('Output must be outside input')
    files = []
    def scan_error(error): raise error
    if source.is_file(): files = [source]
    else:
        for base, directories, names in os.walk(source, onerror=scan_error):
            directories[:] = sorted(d for d in directories if not d.startswith('.') and d != 'failed_episodes'
                                    and not Path(base, d).is_symlink())
            files.extend(Path(base, name) for name in sorted(names) if not name.startswith('.')
                         and Path(name).suffix.lower() in ('.h5', '.hdf5') and not Path(base, name).is_symlink())
    output.mkdir(parents=True, exist_ok=False)
    ops.json_write(output / 'config.json', config)
    results, errors = [], []
    for index, path in enumerate(sorted(files)):
        try:
            value = classify_file(path, config)
            ops.json_write(output / ('record_%06d.json' % index), value)
            results.append(value)
        except (ValueError, KeyError, OSError) as error:
            errors.append(dict(source=str(path), error=str(error)))
    with (output / 'records.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source', 'label', 'evidence_strength', 'reason'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in results)
    summary = dict(schema='robot-hand-usage-batch/1', status='complete' if not errors else 'completed_with_errors',
                   discovered_files=len(files), classified_files=len(results), errors=errors,
                   counts=dict(Counter(row['label'] for row in results)),
                   mode='signals_only_no_image_qc', training_approved=False)
    ops.json_write(output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
