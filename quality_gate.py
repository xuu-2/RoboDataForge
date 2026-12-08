"""Three-way quality routing. Automatic acceptance is distinct from human QC."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

RULE_VERSION = '1'
DEFAULT_POLICY = dict(max_auto_drop_fraction=.05, reject_drop_fraction=.5,
    review_operators=['jump'], review_dispositions=['review', 'skipped_large_correction'],
    require_independent_sensor_timestamps=False)
HUMAN_CHECKS = {'video', 'alignment', 'events', 'action_semantics', 'task_outcome'}


def inspect_candidate(manifest_path):
    import robot_data_ops as ops
    path = Path(manifest_path)
    m = ops.verify_manifest(path)
    errors, segments = [], []
    unchanged = ops.digest(m['source']) == m['source_sha256']
    if not unchanged: errors.append('Source SHA256 changed')
    if not m['segments']: errors.append('No retained segments')
    fps = m['config']['export']['fps']
    tolerance = m['config']['export']['timestamp_tolerance_s']
    for segment in m['segments']:
        with h5py.File(path.parent / segment['file'], 'r') as h:
            n, idx, t = len(h['timestamp']), h['source_index'][:], h['timestamp'][:]
            if not np.array_equal(idx, np.arange(segment['start'], segment['stop'])):
                errors.append('Source index mismatch: ' + segment['file'])
            if any(len(h[k]) != n or not np.all(np.isfinite(h[k][:])) for k in ['state', 'action']):
                errors.append('Invalid numeric signal: ' + segment['file'])
            grid_error = float(np.max(np.abs((t - t[0]) - np.arange(n) / fps)))
            if not np.all(np.diff(t) > 0) or grid_error > tolerance:
                errors.append('Timeline exceeds target FPS tolerance: ' + segment['file'])
            for camera in m['config']['mapping'].get('cameras', {}):
                if len(h['images'][camera]) != n or h['images'][camera].dtype != np.uint8:
                    errors.append('Invalid camera alignment: ' + camera)
            segments.append(dict(file=segment['file'], frames=n, max_grid_error_s=grid_error,
                state_dim=h['state'].shape[1], action_dim=h['action'].shape[1]))
    return dict(schema='robot-technical-qc/1', status='passed' if not errors else 'failed',
        errors=errors, manifest_sha256=ops.digest(path), source_unchanged=unchanged,
        segments=segments, retained_frames=m['retained_frames'],
        events=dict(Counter(e['operator'] for e in m['events'])),
        human_qc_status='not_evaluated', training_approved=False,
        remaining_checks=sorted(HUMAN_CHECKS), created_at=datetime.now(timezone.utc).isoformat())


def classify(manifest, technical, audit=None):
    policy = dict(DEFAULT_POLICY)
    configured = manifest['config'].get('routing', {})
    if set(configured) - set(policy):
        raise ValueError('Unknown routing policy field')
    policy.update(configured)
    if not 0 <= policy['max_auto_drop_fraction'] <= policy['reject_drop_fraction'] <= 1:
        raise ValueError('Invalid routing drop fractions')
    source_count = manifest['source_frames']
    fraction = 1 - manifest['retained_frames'] / source_count if source_count else 1.
    hard, review, warnings = list(technical['errors']), [], []
    if fraction > policy['reject_drop_fraction']:
        hard.append('Dropped-frame fraction exceeds rejection threshold')
    elif fraction > policy['max_auto_drop_fraction']:
        review.append('Dropped-frame fraction exceeds automatic-pass threshold')
    unresolved = [e for e in manifest['events'] if e['operator'] in policy['review_operators']
                  or e['disposition'] in policy['review_dispositions']]
    if unresolved:
        review.append('Unresolved cleaning events require QC')
    physical_unknown = not audit or audit.get('physical_sensor_synchronization') != 'verified'
    if physical_unknown:
        warnings.append('Shared frame timestamps do not prove independent sensor synchronization')
        if policy['require_independent_sensor_timestamps']:
            review.append('Policy requires independent sensor timestamp evidence')
    if audit and audit.get('row_alignment') == 'failed': hard.append('Modality frame counts differ')
    decision = 'rejected' if hard else 'needs_review' if review else 'auto_pass'
    policy_hash = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(schema='robot-quality-routing/1', rules_version=RULE_VERSION, decision=decision,
        manifest_sha256=technical['manifest_sha256'], policy=policy, policy_sha256=policy_hash,
        reasons=hard if hard else review, warnings=warnings, dropped_fraction=fraction,
        unresolved_event_count=len(unresolved), human_review_required=decision == 'needs_review',
        release_eligible=decision == 'auto_pass', accepted_via='automatic_rules' if decision == 'auto_pass' else None)


def assess(manifest_path):
    import robot_data_ops as ops
    path = Path(manifest_path).resolve()
    m = ops.verify_manifest(path)
    technical = inspect_candidate(path)
    audit_path = path.parent.parent / 'timestamp_audit.json'
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    if audit and audit.get('source_sha256') != m['source_sha256']:
        technical['errors'].append('Time-audit source hash mismatch')
        technical['status'] = 'failed'
    return classify(m, technical, audit)


def automatic_decision(manifest_path, output):
    import robot_data_ops as ops
    report = assess(manifest_path)
    if report['decision'] != 'auto_pass':
        raise ValueError('Sample is not eligible for automatic acceptance')
    decision = dict(schema='robot-qc-auto/1', decision='auto_pass',
        manifest_sha256=report['manifest_sha256'], policy_sha256=report['policy_sha256'],
        rules_version=RULE_VERSION, accepted_via='automatic_rules', human_reviewed=False,
        reviewer=None, created_at=datetime.now(timezone.utc).isoformat())
    ops.json_write(output, decision)
    return decision


def validate_release(manifest_path, decision_path):
    import robot_data_ops as ops
    manifest_path = Path(manifest_path).resolve()
    report = assess(manifest_path)
    if report['decision'] == 'rejected':
        raise ValueError('Rejected data cannot be converted')
    if not decision_path:
        raise ValueError('An automatic-pass or human-QC decision is required before conversion')
    decision_path = Path(decision_path).resolve()
    decision = json.loads(decision_path.read_text(encoding='utf-8'))
    if decision.get('schema') != 'robot-qc-auto/1' and decision.get('decision') != 'approved':
        raise ValueError('A human approval matching this manifest is required')
    if decision.get('manifest_sha256') != ops.digest(manifest_path):
        raise ValueError('A human approval or automatic decision matching this manifest is required')
    state_path = manifest_path.parent.parent / 'workflow_state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if (state_path.parent / state.get('manifest', '')).resolve() == manifest_path:
            latest = state.get('latest_decision')
            if state.get('quality_status') == 'rejected':
                raise ValueError('Rejected data cannot be converted')
            if latest and ops.digest(latest) != ops.digest(decision_path):
                raise ValueError('Quality decision has been superseded')
    if decision.get('schema') == 'robot-qc-auto/1':
        if (report['decision'] != 'auto_pass' or decision.get('decision') != 'auto_pass'
                or decision.get('policy_sha256') != report['policy_sha256']
                or decision.get('rules_version') != RULE_VERSION or decision.get('human_reviewed') is not False
                or decision.get('accepted_via') != 'automatic_rules' or decision.get('reviewer') is not None):
            raise ValueError('Automatic acceptance failed revalidation')
        return 'automatic'
    if (decision.get('schema') != 'robot-qc-decision/1' or decision.get('decision') != 'approved'
            or set(decision.get('checklist', [])) != HUMAN_CHECKS or not decision.get('reviewer')):
        raise ValueError('A human approval matching this manifest is required')
    return 'human'
