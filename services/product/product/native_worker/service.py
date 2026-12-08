"""Single-consumer encrypted SQLite queue shared by push and pull ingress."""
import base64
import hashlib
import hmac
import json
import logging
import socket
import os
import shutil
import subprocess
import sqlite3
import threading
import time
from datetime import datetime
from contextlib import asynccontextmanager, contextmanager
from cryptography.fernet import Fernet
from fastapi import FastAPI, Header, HTTPException
from .runner import Runner, validate_spec
from ..vlm_reservation import promote_job_reservations


class NativeWorker:
    def __init__(self, config, runner=None):
        self.config = config
        config.work_root.mkdir(parents=True, exist_ok=True)
        self.database = config.work_root / 'queue.sqlite3'
        self.cipher = Fernet(base64.urlsafe_b64encode(hashlib.sha256(config.token.encode()).digest()))
        self.runner = runner or Runner(config)
        self.runner.lease_valid = self.lease_valid
        self.stop = threading.Event()
        self.threads = []
        self.active = 0
        self.active_key = None
        self.lock = threading.RLock()
        self.active_lease = None
        self.keys_bootstrapped = False
        with self.connect() as connection:
            connection.execute('CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY, spec BLOB NOT NULL, state TEXT NOT NULL)')
            columns = {row[1] for row in connection.execute('PRAGMA table_info(jobs)')}
            for name, definition in [('lease_id', 'TEXT'), ('attempt_count', 'INTEGER DEFAULT 0'),
                                     ('max_attempts', 'INTEGER DEFAULT 3'), ('next_retry_at', 'REAL DEFAULT 0'),
                                     ('receipt', 'TEXT')]:
                if name not in columns:
                    connection.execute(f'ALTER TABLE jobs ADD COLUMN {name} {definition}')
            connection.execute("UPDATE jobs SET state='QUEUED' WHERE state='PROCESSING'")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.database, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def lease_valid(self, key, lease):
        with self.connect() as connection:
            row = connection.execute('SELECT lease_id, spec FROM jobs WHERE key=?', (key,)).fetchone()
        if row is None or row[0] != lease:
            return False
        spec = json.loads(self.cipher.decrypt(row[1]))
        expiry = spec.get('leaseExpiresAt')
        if expiry is None:
            return True
        deadline = float(expiry) if isinstance(expiry, (int, float)) else datetime.fromisoformat(expiry.replace('Z', '+00:00')).timestamp()
        return deadline > time.time()

    def submit(self, spec):
        validate_spec(spec)
        encrypted = self.cipher.encrypt(json.dumps(spec).encode())
        with self.lock, self.connect() as connection:
            row = connection.execute('SELECT lease_id FROM jobs WHERE key=?', (spec['jobKey'],)).fetchone()
            if row and not self.lease_valid(spec['jobKey'], row[0]):
                connection.execute("UPDATE jobs SET state='QUEUED' WHERE key=? AND state='PROCESSING'", (spec['jobKey'],))
            connection.execute("""INSERT INTO jobs (key, spec, state, lease_id, max_attempts)
                VALUES (?, ?, 'QUEUED', ?, ?) ON CONFLICT(key) DO UPDATE SET
                spec=excluded.spec, lease_id=excluded.lease_id, max_attempts=excluded.max_attempts,
                state=CASE WHEN jobs.state='COMPLETE' THEN jobs.state ELSE 'QUEUED' END,
                receipt=CASE WHEN jobs.state='COMPLETE' THEN jobs.receipt ELSE NULL END,
                next_retry_at=0,
                attempt_count=CASE WHEN jobs.lease_id IS NOT excluded.lease_id THEN 0 ELSE jobs.attempt_count END
                WHERE jobs.state != 'PROCESSING' AND
                (jobs.state != 'FAILED' OR jobs.lease_id IS NOT excluded.lease_id)""",
                (spec['jobKey'], encrypted, spec.get('leaseId'), max(1, min(10, int(spec.get('maxAttempts', 3))))))
        return self.snapshot(spec['jobKey'])

    def snapshot(self, key):
        with self.connect() as connection:
            row = connection.execute('SELECT state, receipt FROM jobs WHERE key=?', (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        if row[1]:
            return dict(json.loads(row[1]), jobKey=key, state=row[0])
        root = self.config.work_root / key
        for name in ('result.json', 'progress.json'):
            if (root / name).exists():
                return dict(json.loads((root / name).read_text('utf-8')), jobKey=key, state=row[0])
        return {'jobKey': key, 'state': row[0]}

    def health(self):
        gpu = False
        if shutil.which('nvidia-smi'):
            try:
                gpu = subprocess.run(['nvidia-smi', '-L'], capture_output=True, timeout=3,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                pass
        lama = False
        try:
            from ..native_synthesis.pipeline import ROOT, _probe_lama_endpoint
            manifest = ROOT / '.runtime/parallel-services.json'
            if manifest.is_file():
                endpoint = json.loads(manifest.read_text('utf-8')).get('lama', {}).get('url')
                lama = bool(endpoint and _probe_lama_endpoint(endpoint))
        except Exception:
            pass
        from ..native_synthesis.compiler_bridge import resolve_render_backend
        render_backend = resolve_render_backend(self.config.render_backend)
        with self.lock:
            active = self.active
        return dict(workerId=self.config.worker_id, hostname=socket.gethostname(),
                    renderBackend=render_backend,
                    lamaHealthy=lama, gpuAvailable=gpu, activeJobs=active)

    def backend(self, suffix, body):
        response = self.runner.client.post(self.config.backend_url.rstrip('/') + '/ppt/internal/worker/' + suffix,
            headers={'Authorization': 'Bearer ' + self.config.token,
                     'X-Worker-Id': self.config.worker_id}, json=body)
        response.raise_for_status()
        payload = response.json()
        if payload.get('code') != 200:
            raise RuntimeError('Backend rejected worker request')
        return payload.get('data', {})

    def bootstrap_keys_once(self):
        if self.keys_bootstrapped:
            return
        try:
            from ..config.loader import load_config
            moma = load_config(worker_defaults=False).providers.get('moma')
            raw_keys = moma.raw_keys() if moma is not None else []
            if not raw_keys:
                self.keys_bootstrapped = True
                return
            self.backend('bootstrap-keys', dict(
                provider='moma',
                namePrefix='moma-4090',
                baseUrl=(moma.base_url or 'https://moma.cmecloud.cn/v1'),
                rawKeysText='\n'.join(raw_keys),
                weight=100,
                maxConcurrency=4,
                dailyLimit=None,
            ))
            self.keys_bootstrapped = True
        except Exception:
            pass

    def heartbeat_loop(self):
        while not self.stop.is_set():
            try:
                self.backend('heartbeat', self.health())
                self.bootstrap_keys_once()
                with self.lock:
                    if self.active_key and self.lease_valid(self.active_key, self.active_lease):
                        snapshot = self.snapshot(self.active_key)
                        self.backend('jobs/' + self.active_key + '/progress', dict(
                            workerId=self.config.worker_id, leaseId=self.active_lease, state='PROCESSING',
                            processed=snapshot.get('processed', 0), pageStages=snapshot.get('pageStages', {}), keyMetrics=[]))
            except Exception:
                pass
            self.stop.wait(15)

    def tick(self):
        # Retry terminal failure notification independently of execution attempts.
        with self.connect() as connection:
            pending = connection.execute("SELECT key, receipt FROM jobs WHERE state='FAILED' AND receipt IS NOT NULL").fetchall()
        for key, encoded in pending:
            receipt = json.loads(encoded)
            if receipt.get('failureReportPending'):
                try:
                    if self.lease_valid(key, receipt.get('leaseId')):
                        self.backend('jobs/' + key + '/fail', {k: v for k, v in receipt.items() if k != 'failureReportPending'})
                except Exception:
                    continue
                receipt.pop('failureReportPending')
                with self.connect() as connection:
                    connection.execute('UPDATE jobs SET receipt=? WHERE key=? AND lease_id IS ?', (json.dumps(receipt), key, receipt.get('leaseId')))
        with self.lock, self.connect() as connection:
            if self.active_key is not None:
                return
            connection.execute('BEGIN IMMEDIATE')
            candidates = connection.execute("SELECT key, spec, attempt_count, max_attempts, lease_id FROM jobs WHERE state='QUEUED' AND next_retry_at<=? ORDER BY rowid", (time.time(),)).fetchall()
            row = next((candidate for candidate in candidates if self.lease_valid(candidate[0], candidate[4])), None)
            if row:
                connection.execute("UPDATE jobs SET state='PROCESSING', attempt_count=attempt_count+1 WHERE key=?", (row[0],))
                self.active = 1
                self.active_key = row[0]
                self.active_lease = row[4]
        if row is None and self.config.mode in ('pull', 'both'):
            job = self.backend('claim', {'workerId': self.config.worker_id}).get('job')
            if job:
                self.submit(job)
            return
        if row is None:
            return
        key, encrypted, attempts, maximum, lease = row
        receipt = {}
        try:
            spec = json.loads(self.cipher.decrypt(encrypted))
            receipt = self.runner.run(spec) or {}
        except Exception:
            if not self.lease_valid(key, lease):
                with self.connect() as connection:
                    connection.execute("UPDATE jobs SET attempt_count=MAX(0, attempt_count-1) WHERE key=? AND lease_id IS ?", (key, lease))
                state = 'QUEUED'
            else:
                state = 'FAILED' if attempts + 1 >= maximum else 'QUEUED'
            if state == 'FAILED' and self.lease_valid(key, lease):
                receipt = dict(workerId=self.config.worker_id, leaseId=lease, state='FAILED', failureReason='Worker attempts exhausted')
                try:
                    self.backend('jobs/' + key + '/fail', receipt)
                except Exception:
                    # Persist a terminal receipt even if the upstream is unavailable.
                    receipt['failureReportPending'] = True
        else:
            state = 'COMPLETE'
        with self.lock, self.connect() as connection:
            updated = connection.execute('UPDATE jobs SET state=?, next_retry_at=?, receipt=? WHERE key=? AND lease_id IS ? AND state=\'PROCESSING\'',
                (state, time.time() + min(60, 2 ** (attempts + 1)), json.dumps(receipt) if state != 'QUEUED' else None, key, lease))
            if updated.rowcount and state in ('COMPLETE', 'FAILED'):
                scratch = self.config.work_root / key
                try:
                    promote_job_reservations(scratch)
                except OSError:
                    logging.getLogger(__name__).warning('Retained job scratch after VLM reservation migration failed')
                else:
                    shutil.rmtree(scratch, ignore_errors=True)
            self.active = 0
            self.active_key = None
            self.active_lease = None

    def loop(self):
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception:
                pass
            self.stop.wait(2)

    def start(self):
        for target in (self.loop, self.heartbeat_loop):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=5)


def create_app(worker):
    @asynccontextmanager
    async def lifespan(app):
        worker.start()
        yield
        worker.close()

    app = FastAPI(lifespan=lifespan)

    def authenticate(authorization):
        if not hmac.compare_digest(authorization or '', 'Bearer ' + worker.config.token):
            raise HTTPException(401, 'Unauthorized')

    @app.get('/internal/v1/health')
    def health(authorization: str | None = Header(default=None)):
        authenticate(authorization)
        return worker.health()

    @app.post('/internal/v1/jobs')
    def submit(spec: dict, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        try:
            return worker.submit(spec)
        except (KeyError, ValueError):
            raise HTTPException(422, 'Invalid job specification') from None

    @app.get('/internal/v1/jobs/{key}')
    def snapshot(key: str, authorization: str | None = Header(default=None)):
        authenticate(authorization)
        try:
            return worker.snapshot(key)
        except KeyError:
            raise HTTPException(404, 'Job not found') from None

    return app
