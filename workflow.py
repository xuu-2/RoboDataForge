"""Prepare a robot episode, review it in a local QC workbench, export and reload."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import secrets
import re
import subprocess
import sys
import threading
import time
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import h5py
import numpy as np
from PIL import Image

import robot_data_ops as ops
import time_alignment
import quality_gate

PROFILES = ('openpi-v21', 'lingbot-v30')
CHECKS = ('video', 'alignment', 'events', 'action_semantics', 'task_outcome')


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def technical_qc(manifest_path):
    return quality_gate.inspect_candidate(manifest_path)


def prepare(source, config_path, case):
    case = Path(case).resolve()
    case.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    try:
        m = ops.process(source, config, case / 'candidates')
        audit = time_alignment.audit(source, config)
    except (ValueError, KeyError, OSError) as error:
        rejection = dict(schema='robot-quality-routing/1', decision='rejected',
            reasons=[str(error)], failure_stage='input_or_cleaning', release_eligible=False,
            human_review_required=False, source=str(Path(source).resolve()))
        ops.json_write(case / 'routing.json', rejection)
        atomic_json(case / 'workflow_state.json', dict(stage='rejected', quality_status='rejected',
            human_qc_status='not_required', production_exports=[], integration_exports=[], latest_decision=None,
            rejection_reasons=rejection['reasons']))
        return dict(case=str(case), routing=rejection)
    ops.json_write(case / 'timestamp_audit.json', audit)
    report = technical_qc(case / 'candidates/manifest.json')
    ops.json_write(case / 'technical_qc.json', report)
    routing = quality_gate.classify(m, report, audit)
    ops.json_write(case / 'routing.json', routing)
    decision_path = None
    if routing['decision'] == 'auto_pass':
        (case / 'decisions').mkdir()
        decision_path = case / 'decisions/automatic-pass.json'
        quality_gate.automatic_decision(case / 'candidates/manifest.json', decision_path)
    stages = {'auto_pass': 'ready_for_conversion', 'needs_review': 'ready_for_review', 'rejected': 'rejected'}
    atomic_json(case / 'workflow_state.json', dict(stage=stages[routing['decision']], quality_status=routing['decision'],
        human_qc_status='pending_review' if routing['decision'] == 'needs_review' else 'not_required',
        manifest='candidates/manifest.json', integration_exports=[], production_exports=[],
        latest_decision=str(decision_path) if decision_path else None,
        defer_conversion=bool(config.get('batch_context', {}).get('defer_conversion', False))))
    return dict(case=str(case), technical_qc=report, routing=routing, source_frames=m['source_frames'])


def execute_exports(case, executors_path, verification_only, decision=None, update=None):
    case = Path(case).resolve()
    manifest = case / 'candidates/manifest.json'
    state = json.loads((case / 'workflow_state.json').read_text())
    decision = decision or state.get('latest_decision')
    quality_gate.validate_release(manifest, decision)
    report = technical_qc(manifest)
    if report['status'] != 'passed':
        raise ValueError('Technical QC failed: ' + '; '.join(report['errors']))
    executors_path = Path(executors_path).resolve()
    executors = json.loads(executors_path.read_text(encoding='utf-8'))
    outputs = []
    label = str(time.time_ns())
    group = case / ('quarantine' if verification_only else 'exports')
    group.mkdir(exist_ok=True)
    for profile in PROFILES:
        executor = executors[profile]
        executable = Path(executor['python']).expanduser()
        pythonpath = Path(executor['pythonpath']).expanduser()
        if not executable.is_absolute(): executable = executors_path.parent / executable
        if not pythonpath.is_absolute(): pythonpath = executors_path.parent / pythonpath
        output = group / (profile + '-' + label)
        command = [str(executable), str(Path(__file__).with_name('robot_data_ops.py')),
                   'verify-export' if verification_only else 'export', str(manifest), '--output', str(output),
                   '--repo-id', 'local/zerith_' + profile.replace('-', '_'), '--profile', profile]
        if decision:
            command += ['--decision-file', str(decision)]
        environment = dict(os.environ)
        environment['PYTHONPATH'] = str(pythonpath)
        environment['HF_HUB_OFFLINE'] = '1'
        environment['HF_DATASETS_OFFLINE'] = '1'
        environment['OMP_NUM_THREADS'] = '1'
        environment['MKL_NUM_THREADS'] = '1'
        environment['OPENBLAS_NUM_THREADS'] = '1'
        log = case / (profile + '-' + label + '.log')
        if update:
            update(stage='exporting', active_profile=profile, log=log.name)
        with log.open('xb') as stream:
            subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
            if not verification_only:
                subprocess.run([str(executable), str(Path(__file__).with_name('robot_data_ops.py')),
                    'verify-loader', str(manifest), '--output', str(output), '--profile', profile],
                    env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
        verification = json.loads((output / 'loader_verification.json').read_text())
        outputs.append(dict(profile=profile, path=str(output), verification=verification, log=log.name))
        if update:
            update(completed_exports=outputs)
    return outputs


class Workbench:
    def __init__(self, case, executors):
        self.case = Path(case).resolve()
        self.executors = Path(executors).resolve()
        self.manifest = self.case / 'candidates/manifest.json'
        self.m = ops.verify_manifest(self.manifest)
        self.lock = threading.Lock()
        self.review_lock = threading.Lock()
        self.busy = False
        token_path = self.case / '.web-token'
        if token_path.exists():
            self.token = token_path.read_text().strip()
        else:
            self.token = secrets.token_urlsafe(32)
            token_path.write_text(self.token)
            token_path.chmod(0o600)

    def state(self):
        return json.loads((self.case / 'workflow_state.json').read_text())

    def update(self, **values):
        with self.lock:
            state = self.state()
            state.update(values, updated_at=time.time())
            atomic_json(self.case / 'workflow_state.json', state)

    def export_async(self, verification_only, decision=None):
        with self.lock:
            if self.busy:
                raise ValueError('An export job is already running')
            self.busy = True
        def run():
            try:
                result = execute_exports(self.case, self.executors, verification_only, decision, self.update)
                key = 'integration_exports' if verification_only else 'production_exports'
                self.update(stage='integration_verified' if verification_only else 'complete',
                            **{key: result}, error=None, active_profile=None)
            except Exception as error:
                self.update(stage='failed', error=str(error))
            finally:
                self.busy = False
        threading.Thread(target=run, daemon=True).start()

    def payload(self):
        mapping = self.m['config']['mapping']
        with h5py.File(self.m['source'], 'r') as h:
            raw_t = h[mapping['timestamp']][:]
            scale = {'ms': .001, 's': 1., 'us': 1e-6, 'ns': 1e-9}[mapping['timestamp_unit']]
            t = (raw_t.astype(np.float64) - float(raw_t[0])) * scale
            state = ops.read_signal(h, mapping['state'], len(t), 'state')
            action = ops.read_signal(h, mapping['action'], len(t), 'action')
        return dict(state=self.state(), busy=self.busy, csrf=self.token, case_id=self.case.name,
            routing=json.loads((self.case / 'routing.json').read_text()) if (self.case / 'routing.json').exists() else None,
            timestamp_audit=json.loads((self.case / 'timestamp_audit.json').read_text()) if (self.case / 'timestamp_audit.json').exists() else None,
            technical_qc=json.loads((self.case / 'technical_qc.json').read_text()),
            hand_usage=self.m.get('metrics', {}).get('hand_usage'),
            frames=len(t), fps=self.m['config']['export']['fps'], times=t.tolist(), cameras=list(mapping.get('cameras', {})),
            state_values=state.tolist(), action_values=action.tolist(), names=mapping.get('action_names', []),
            events=self.m['events'], task=mapping['task'], segments=self.m['segments'],
            profile_status='Experimental thresholds; physical synchronization and task outcome require human review')

    def frame(self, camera, index, candidate):
        mapping = self.m['config']['mapping']
        if camera not in mapping.get('cameras', {}) or not 0 <= index < self.m['source_frames']:
            raise ValueError('Unknown camera or frame')
        if candidate:
            for segment in self.m['segments']:
                if segment['start'] <= index < segment['stop']:
                    with h5py.File(self.manifest.parent / segment['file'], 'r') as h:
                        array = h['images'][camera][index - segment['start']]
                    buffer = io.BytesIO()
                    Image.fromarray(array).save(buffer, format='JPEG', quality=85)
                    return buffer.getvalue()
            raise ValueError('This source frame was excluded')
        with h5py.File(self.m['source'], 'r') as h:
            ds, shape, encoding = ops.camera_layout(h, mapping['cameras'][camera], self.m['source_frames'])
            if encoding == 'jpeg':
                value = ds[index]
                return bytes(value) if isinstance(value, bytes) else value.tobytes()
            buffer = io.BytesIO()
            Image.fromarray(ops.camera_frame(ds, index, shape, encoding)).save(buffer, format='JPEG')
            return buffer.getvalue()


def serve(case, executors, host, port):
    app = Workbench(case, executors)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Do not log bootstrap tokens.

        def authenticated(self):
            cookie = SimpleCookie()
            cookie.load(self.headers.get('Cookie', ''))
            return 'qc_session' in cookie and secrets.compare_digest(cookie['qc_session'].value, app.token)

        def send(self, status, body, mime='application/json'):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if parsed.path == '/' and secrets.compare_digest(query.get('token', [''])[0], app.token):
                self.send_response(303)
                self.send_header('Set-Cookie', 'qc_session=' + app.token + '; HttpOnly; SameSite=Strict; Path=/')
                self.send_header('Location', '/')
                self.end_headers()
                return
            if not self.authenticated():
                self.send(401, {'error': 'Open the workbench using its private access link'})
                return
            try:
                if parsed.path == '/':
                    self.send(200, Path(__file__).with_name('web').joinpath('qc.html').read_bytes(), 'text/html; charset=utf-8')
                elif parsed.path == '/api/status':
                    self.send(200, app.payload())
                elif parsed.path == '/api/frame':
                    data = app.frame(query['camera'][0], int(query['frame'][0]), query.get('candidate', ['0'])[0] == '1')
                    self.send(200, data, 'image/jpeg')
                elif parsed.path == '/api/video':
                    camera = query['camera'][0]
                    if camera not in app.m['config']['mapping'].get('cameras', {}):
                        raise ValueError('Unknown camera')
                    video = Path(app.m['source']).parent / 'videos/rs' / (camera + '.mp4')
                    size = video.stat().st_size
                    start, end, status = 0, size - 1, 200
                    if self.headers.get('Range'):
                        match = re.fullmatch(r'bytes=(\d+)-(\d*)', self.headers['Range'])
                        if not match:
                            self.send(416, {'error': 'Unsupported range'})
                            return
                        start = int(match[1]); end = min(int(match[2]) if match[2] else end, end)
                        if start > end:
                            self.send(416, {'error': 'Range outside video'})
                            return
                        status = 206
                    self.send_response(status)
                    self.send_header('Content-Type', 'video/mp4')
                    self.send_header('Accept-Ranges', 'bytes')
                    self.send_header('Content-Length', str(end - start + 1))
                    if status == 206:
                        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                    self.end_headers()
                    with video.open('rb') as stream:
                        stream.seek(start)
                        remaining = end - start + 1
                        while remaining:
                            chunk = stream.read(min(65536, remaining))
                            if not chunk: break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                elif parsed.path == '/api/log':
                    name = app.state().get('log', '')
                    if not name or Path(name).name != name:
                        self.send(200, {'text': ''})
                    else:
                        self.send(200, {'text': (app.case / name).read_text(errors='replace')[-12000:]})
                else:
                    self.send(404, {'error': 'Not found'})
            except Exception as error:
                self.send(400, {'error': str(error)})

        def do_POST(self):
            if not self.authenticated() or not secrets.compare_digest(self.headers.get('X-QC-Token', ''), app.token):
                self.send(403, {'error': 'Authentication and CSRF token required'})
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 16384:
                    raise ValueError('Invalid request length')
                body = json.loads(self.rfile.read(length))
                if self.path == '/api/integration':
                    if app.state().get('defer_conversion'):
                        raise ValueError('Batch cases are converted through the batch converter')
                    quality_gate.validate_release(app.manifest, app.state().get('latest_decision'))
                    app.export_async(True)
                elif self.path == '/api/review':
                    with app.review_lock:
                        if app.busy:
                            raise ValueError('Wait for the current export job to finish')
                        decisions = app.case / 'reviews'
                        decisions.mkdir(exist_ok=True)
                        decision = decisions / ('review-' + str(time.time_ns()) + '.json')
                        result = ops.review(app.manifest, decision, body.get('reviewer', ''),
                            body.get('decision', ''), body.get('note', ''), body.get('checklist', []))
                        app.update(human_qc_status=result['decision'], latest_decision=str(decision),
                            quality_status='qc_pass' if result['decision'] == 'approved' else 'rejected')
                        if result['decision'] == 'approved':
                            if not app.state().get('defer_conversion'):
                                app.export_async(False, decision)
                        else:
                            app.update(stage='rejected', excluded_from_conversion=True)
                else:
                    self.send(404, {'error': 'Not found'})
                    return
                self.send(202, {'accepted': True})
            except Exception as error:
                self.send(400, {'error': str(error)})
    server = ThreadingHTTPServer((host, port), Handler)
    actual_port = server.server_address[1]
    atomic_json(app.case / 'web-session.json', dict(pid=os.getpid(), host=host, port=actual_port, token_file='.web-token'))
    print('QC workbench listening on ' + host + ':' + str(actual_port), flush=True)
    server.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    a = commands.add_parser('prepare')
    a.add_argument('source'); a.add_argument('--config', required=True); a.add_argument('--case', required=True)
    a = commands.add_parser('integration')
    a.add_argument('--case', required=True); a.add_argument('--executors', required=True)
    a = commands.add_parser('convert', help='Convert only automatically passed or human-QC-passed data')
    a.add_argument('--case', required=True); a.add_argument('--executors', required=True)
    a = commands.add_parser('serve')
    a.add_argument('--case', required=True); a.add_argument('--executors', required=True)
    a.add_argument('--host', default='127.0.0.1'); a.add_argument('--port', type=int, default=7891)
    a = commands.add_parser('run', help='Prepare, audit, verify both export formats, then open the QC service')
    a.add_argument('source'); a.add_argument('--config', required=True); a.add_argument('--case', required=True)
    a.add_argument('--executors', required=True)
    a.add_argument('--host', default='127.0.0.1'); a.add_argument('--port', type=int, default=7891)
    args = p.parse_args()
    if args.command == 'prepare':
        result = prepare(args.source, args.config, args.case)
    elif args.command == 'run':
        prepared = prepare(args.source, args.config, args.case)
        if prepared['routing']['decision'] == 'rejected':
            print(json.dumps(prepared, ensure_ascii=False, indent=2))
            return
        app = Workbench(args.case, args.executors)
        if prepared['routing']['decision'] == 'auto_pass':
            try:
                outputs = execute_exports(args.case, args.executors, False, update=app.update)
                app.update(stage='complete', production_exports=outputs, error=None, active_profile=None)
            except Exception as error:
                app.update(stage='failed', error=str(error))
                raise
        serve(args.case, args.executors, args.host, args.port)
        return
    elif args.command in ('integration', 'convert'):
        app = Workbench(args.case, args.executors)
        try:
            result = execute_exports(args.case, args.executors, args.command == 'integration', update=app.update)
        except Exception as error:
            app.update(stage='failed', error=str(error))
            raise
        key = 'integration_exports' if args.command == 'integration' else 'production_exports'
        app.update(stage='integration_verified' if args.command == 'integration' else 'complete',
                   **{key: result}, error=None, active_profile=None)
    else:
        serve(args.case, args.executors, args.host, args.port)
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
