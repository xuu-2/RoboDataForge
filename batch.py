"""Resumable directory batches: clean, route, review, then merge released episodes."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import h5py

import quality_gate
import robot_data_ops as ops
import workflow

SCHEMA = 'robot-batch/1'


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def tool_fingerprint():
    root = Path(__file__).resolve().parent
    return canonical_hash({name: ops.digest(root / name) for name in
        ['batch.py', 'collection_export.py', 'robot_data_ops.py', 'hand_usage.py', 'workflow.py', 'quality_gate.py', 'time_alignment.py']})


@contextmanager
def locked(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.batch.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            if not stream.read(1): stream.write(b'0'); stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield root
        finally:
            if os.name == 'nt':
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def save(root, state):
    state['updated_at'] = time.time()
    workflow.atomic_json(root / 'batch_state.json', state)


def readiness(state):
    statuses = [state['entries'][key]['status'] for key in state.get('active_ids', [])]
    if 'needs_review' in statuses: return 'awaiting_qc'
    if any(s in ('failed', 'processing', 'deferred') for s in statuses) or state.get('deferred') or state.get('scan_errors'):
        return 'awaiting_retry'
    return 'cleaning_complete'


def scan(source_root):
    found = []
    for base, directories, names in os.walk(source_root):
        directories[:] = sorted(d for d in directories if not d.startswith('.') and d != 'failed_episodes'
                                and not Path(base, d).is_symlink())
        for name in sorted(names):
            p = Path(base, name)
            if p.suffix.lower() in ('.h5', '.hdf5') and not p.is_symlink() and p.is_file(): found.append(p.resolve())
    return sorted(found)


def stable_fingerprint(source, settle_seconds):
    before = source.stat()
    if time.time() - before.st_mtime < settle_seconds:
        raise ValueError('Source is too recent; wait until recording finishes')
    digest = ops.digest(source)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Source changed during fingerprinting')
    return digest, before.st_size, before.st_mtime_ns


def task_label(source, config, mode):
    if mode == 'config':
        value, origin = config['mapping'].get('task'), 'explicit_batch_config'
    else:
        value, origin = None, None
        with h5py.File(source, 'r') as h:
            for name in ('instruction', 'language_instruction', 'task_name'):
                if name in h.attrs:
                    candidate = h.attrs[name]
                    if isinstance(candidate, bytes): candidate = candidate.decode('utf-8')
                    if isinstance(candidate, str) and candidate.strip():
                        value, origin = candidate.strip(), 'hdf5_attribute:' + name
                        break
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise ValueError('No task label: add source metadata, or explicitly use --task-mode config for one task')
    return value.strip(), origin


def refresh(entry):
    case = Path(entry['case']) if entry.get('case') else None
    if case and (case / 'workflow_state.json').exists():
        state = json.loads((case / 'workflow_state.json').read_text())
        entry['status'] = state.get('quality_status', 'failed')
        entry['decision'] = state.get('latest_decision')
        manifest = case / 'candidates/manifest.json'
        if manifest.exists():
            m = ops.verify_manifest(manifest)
            if ops.digest(m['source']) != m['source_sha256']: raise ValueError('Source changed since cleaning')
            entry.update(manifest=str(manifest), retained_frames=m['retained_frames'], segments=len(m['segments']))
            entry['hand_usage'] = m.get('metrics', {}).get('hand_usage')
            if entry['status'] in ('auto_pass', 'qc_pass'):
                quality_gate.validate_release(manifest, entry['decision'])
        elif entry['status'] != 'rejected':
            raise ValueError('Incomplete case has no valid candidate manifest')
    return entry


def reports(root, state):
    active = [state['entries'][key] for key in state.get('active_ids', [])]
    queue = [dict(id=e['id'], source=e['source'], task=e.get('task'), case=e.get('case'),
                  reasons=e.get('reasons', [])) for e in active if e['status'] == 'needs_review']
    workflow.atomic_json(root / 'qc_queue.json', queue)
    summary = dict(schema=SCHEMA, status=state.get('stage'), unique_inputs=len(active),
        counts=dict(Counter(e['status'] for e in active)), duplicates=len(state.get('duplicates', [])),
        deferred=len(state.get('deferred', [])), scan_errors=len(state.get('scan_errors', [])),
        accepted_frames=sum(e.get('retained_frames', 0) for e in active if e['status'] in ('auto_pass', 'qc_pass')),
        exports=state.get('exports', []),
        hand_usage_counts=dict(Counter((e.get('hand_usage') or {}).get('label', 'not_classified') for e in active)))
    workflow.atomic_json(root / 'summary.json', summary)
    with (root / 'records.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'source', 'task', 'status', 'hand_usage', 'retained_frames', 'case', 'reasons'])
        writer.writeheader()
        for e in active:
            writer.writerow({key: ('; '.join(e.get(key, [])) if key == 'reasons' else
                (e.get('hand_usage') or {}).get('label', 'not_classified') if key == 'hand_usage' else e.get(key, '')) for key in writer.fieldnames})
    return summary


def process_batch(source_root, config_path, output, task_mode='metadata', settle_seconds=5):
    source_root, output = Path(source_root).resolve(), Path(output).resolve()
    if not source_root.is_dir(): raise ValueError('Input directory does not exist')
    if output == source_root or source_root in output.parents:
        raise ValueError('Batch output must be outside the input directory')
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    settings = dict(source_root=str(source_root), config_sha256=canonical_hash(config), task_mode=task_mode,
                    tool_fingerprint=tool_fingerprint(), settle_seconds=settle_seconds)
    with locked(output) as root:
        state_path = root / 'batch_state.json'
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get('schema') != SCHEMA or state['settings'] != settings:
                raise ValueError('Batch configuration/tool version differs; use a new output directory')
        else:
            if any(p.name != '.batch.lock' for p in root.iterdir()):
                raise ValueError('Refusing to adopt a nonempty unowned output directory')
            state = dict(schema=SCHEMA, settings=settings, entries={}, active_ids=[], duplicates=[], exports=[], stage='processing')
            ops.json_write(root / 'base_config.json', config)
            (root / 'cases').mkdir(); (root / 'configs').mkdir()
        state.update(stage='processing', active_ids=[], duplicates=[], deferred=[], scan_errors=[], scan_complete=False)
        save(root, state)
        seen = {}
        try:
            files = scan(source_root)
            for position, source in enumerate(files, 1):
                try:
                    sha, size, mtime_ns = stable_fingerprint(source, settle_seconds)
                except ValueError as error:
                    state['deferred'].append(dict(source=str(source), reason=str(error))); save(root, state); continue
                except OSError as error:
                    state['scan_errors'].append(dict(source=str(source), reason=str(error))); save(root, state); continue
                if sha in seen:
                    state['duplicates'].append(dict(source=str(source), duplicate_of=seen[sha], sha256=sha))
                    save(root, state); continue
                key = sha
                seen[sha] = key
                state['active_ids'].append(key)
                entry = state['entries'].get(key)
                if entry and entry['status'] not in ('failed', 'processing', 'deferred'):
                    try:
                        refresh(entry)
                        entry['resumed_without_recleaning'] = True
                        save(root, state)
                        print(json.dumps(dict(index=position, total=len(files), id=key, status=entry['status'], reused=True)), flush=True)
                        continue
                    except (ValueError, KeyError, OSError):
                        pass  # Rebuild a missing/incomplete/changed case as a new attempt.
                attempts = int(entry.get('attempts', 0)) + 1 if entry else 1
                case = root / 'cases' / (key[:20] + '-a' + str(attempts))
                entry = dict(id=key, source=str(source), source_sha256=sha, bytes=size, mtime_ns=mtime_ns,
                    case=str(case), status='processing', attempts=attempts, reasons=[])
                state['entries'][key] = entry
                save(root, state)
                try:
                    task, origin = task_label(source, config, task_mode)
                    entry['task'] = task
                    local = copy.deepcopy(config)
                    local['mapping']['task'] = task
                    local['batch_context'] = dict(defer_conversion=True, record_id=key,
                        relative_source=str(source.relative_to(source_root)), task_origin=origin)
                    local_config = root / 'configs' / (key[:20] + '-a' + str(attempts) + '.json')
                    ops.json_write(local_config, local)
                    result = workflow.prepare(source, local_config, case)
                    entry['status'] = result['routing']['decision']
                    entry['reasons'] = result['routing']['reasons']
                    refresh(entry)
                except (ValueError, KeyError, OSError) as error:
                    entry.update(status='rejected', reasons=[str(error)])
                except Exception as error:
                    entry.update(status='failed', reasons=[type(error).__name__ + ': ' + str(error)])
                try: after = source.stat()
                except OSError: after = None
                if after is None or (after.st_size, after.st_mtime_ns) != (size, mtime_ns):
                    entry.update(status='deferred', reasons=['Source changed during processing'])
                save(root, state)
                print(json.dumps(dict(index=position, total=len(files), id=key, task=entry.get('task'), status=entry['status'])), flush=True)
        except KeyboardInterrupt:
            state['stage'] = 'interrupted'; save(root, state); reports(root, state)
            raise
        state['scan_complete'] = True
        state['stage'] = readiness(state)
        save(root, state)
        return reports(root, state)


def dataset_unchanged(output):
    output = Path(output)
    report = output / 'loader_verification.json'
    if not report.exists(): return False
    value = json.loads(report.read_text())
    expected = value.get('artifact_sha256', {})
    if value.get('status') != 'passed' or not expected: return False
    current = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file() and p.name != 'loader_verification.json'}
    return current == set(expected) and all(ops.digest(output / name) == sha for name, sha in expected.items())


def convert_batch(output, executors_path, accepted_only=False):
    with locked(output) as root:
        state = json.loads((root / 'batch_state.json').read_text())
        if state['settings']['tool_fingerprint'] != tool_fingerprint():
            raise ValueError('Tool version differs; use a new batch output')
        if not state.get('scan_complete') and not accepted_only:
            state['stage'] = 'awaiting_processing'; save(root, state)
            return reports(root, state)
        selected, blockers = [], []
        for key in state['active_ids']:
            entry = state['entries'][key]
            try: refresh(entry)
            except (ValueError, KeyError, OSError) as error:
                entry.update(status='failed', reasons=[str(error)])
            if entry['status'] in ('auto_pass', 'qc_pass'):
                selected.append(dict(id=key, manifest=entry['manifest'], decision=entry['decision'],
                    manifest_sha256=ops.digest(entry['manifest']), decision_sha256=ops.digest(entry['decision'])))
            elif entry['status'] != 'rejected': blockers.append(entry['id'])
        if not accepted_only and (blockers or state.get('deferred') or state.get('scan_errors')):
            state['stage'] = 'awaiting_qc_or_retry'; save(root, state)
            return reports(root, state)
        if not selected:
            state['stage'] = 'nothing_to_convert'; save(root, state)
            return reports(root, state)
        selection = dict(schema='robot-batch-selection/1', records=selected)
        signature = canonical_hash(selection)
        selections = root / 'selections'; selections.mkdir(exist_ok=True)
        selection_path = selections / (signature + '.json')
        if not selection_path.exists(): ops.json_write(selection_path, selection)
        executors_path = Path(executors_path).resolve()
        executors = json.loads(executors_path.read_text(encoding='utf-8'))
        export_root = root / 'exports'; export_root.mkdir(exist_ok=True)
        for profile in workflow.PROFILES:
            previous = next((e for e in reversed(state['exports']) if e['profile'] == profile
                and e['selection_sha256'] == signature and e['status'] == 'complete' and dataset_unchanged(e['path'])), None)
            if previous:
                print(json.dumps(dict(profile=profile, reused=True, path=previous['path'])), flush=True)
                continue
            executor = executors[profile]
            executable, pythonpath = Path(executor['python']).expanduser(), Path(executor['pythonpath']).expanduser()
            if not executable.is_absolute(): executable = executors_path.parent / executable
            if not pythonpath.is_absolute(): pythonpath = executors_path.parent / pythonpath
            label = profile + '-' + signature[:12] + '-' + str(time.time_ns())
            destination = export_root / label
            entry = dict(profile=profile, selection_sha256=signature, path=str(destination), status='running')
            state['exports'].append(entry); state['stage'] = 'converting'; save(root, state)
            environment = dict(os.environ, PYTHONPATH=str(pythonpath), HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            log = root / (label + '.log')
            try:
                with log.open('xb') as stream:
                    subprocess.run([str(executable), str(Path(__file__).with_name('collection_export.py')),
                        '--selection', str(selection_path), '--output', str(destination),
                        '--repo-id', 'local/robot_batch_' + profile.replace('-', '_'), '--profile', profile],
                        env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
                verification = json.loads((destination / 'loader_verification.json').read_text())
                entry.update(status='complete', verification=verification, log=str(log))
                entry['verification'] = {k: v for k, v in verification.items() if k != 'artifact_sha256'}
            except Exception as error:
                entry.update(status='failed', error=str(error), log=str(log))
                state['stage'] = 'conversion_failed'; save(root, state); reports(root, state)
                raise
            save(root, state)
            print(json.dumps(dict(profile=profile, path=str(destination), verification=entry['verification'])), flush=True)
        incomplete = blockers or state.get('deferred') or state.get('scan_errors') or not state.get('scan_complete')
        state['stage'] = 'accepted_subset_complete' if incomplete else 'complete'
        save(root, state)
        return reports(root, state)


def review_batch(output, record_id, reviewer, decision, note, checklist):
    with locked(output) as root:
        state = json.loads((root / 'batch_state.json').read_text())
        matches = [key for key in state['active_ids'] if key == record_id or key.startswith(record_id)]
        if len(matches) != 1: raise ValueError('Record ID must identify exactly one active entry')
        entry = state['entries'][matches[0]]
        refresh(entry)
        if entry['status'] != 'needs_review': raise ValueError('Only QC-queue entries need a manual decision')
        case = Path(entry['case']); reviews = case / 'reviews'; reviews.mkdir(exist_ok=True)
        path = reviews / ('batch-review-' + str(time.time_ns()) + '.json')
        ops.review(entry['manifest'], path, reviewer, decision, note, checklist)
        refresh(entry); state['stage'] = readiness(state); save(root, state)
        return reports(root, state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('process', 'run'):
        a = sub.add_parser(name)
        a.add_argument('--input', required=True); a.add_argument('--config', required=True)
        a.add_argument('--output', required=True); a.add_argument('--task-mode', choices=['metadata', 'config'], default='metadata')
        a.add_argument('--settle-seconds', type=float, default=5)
        if name == 'run':
            a.add_argument('--executors', required=True); a.add_argument('--accepted-only', action='store_true')
    a = sub.add_parser('convert')
    a.add_argument('--batch', required=True); a.add_argument('--executors', required=True)
    a.add_argument('--accepted-only', action='store_true')
    a = sub.add_parser('review')
    a.add_argument('--batch', required=True); a.add_argument('--id', required=True)
    a.add_argument('--reviewer', required=True); a.add_argument('--decision', choices=['approved', 'rejected'], required=True)
    a.add_argument('--note', required=True); a.add_argument('--checklist', nargs='*', default=[])
    a = sub.add_parser('serve-qc')
    a.add_argument('--batch', required=True); a.add_argument('--id', required=True); a.add_argument('--executors', required=True)
    a.add_argument('--host', default='127.0.0.1'); a.add_argument('--port', type=int, default=7892)
    args = p.parse_args()
    if args.command in ('process', 'run'):
        if args.settle_seconds < 0: p.error('settle-seconds must be nonnegative')
        result = process_batch(args.input, args.config, args.output, args.task_mode, args.settle_seconds)
        if args.command == 'run': result = convert_batch(args.output, args.executors, args.accepted_only)
    elif args.command == 'convert': result = convert_batch(args.batch, args.executors, args.accepted_only)
    elif args.command == 'review': result = review_batch(args.batch, args.id, args.reviewer, args.decision, args.note, args.checklist)
    else:
        root = Path(args.batch).resolve(); state = json.loads((root / 'batch_state.json').read_text())
        matches = [k for k in state['active_ids'] if k == args.id or k.startswith(args.id)]
        if len(matches) != 1: raise ValueError('Record ID must identify one active entry')
        workflow.serve(state['entries'][matches[0]]['case'], args.executors, args.host, args.port)
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
