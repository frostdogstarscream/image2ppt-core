"""Single-consumer encrypted SQLite queue shared by push and pull ingress."""
import base64
import hashlib
import hmac
import json
import socket
import os
import shutil
import subprocess
import sqlite3
import threading
from contextlib import asynccontextmanager
from cryptography.fernet import Fernet
from fastapi import FastAPI, Header, HTTPException
from .runner import Runner, validate_spec


class NativeWorker:
    def __init__(self, config, runner=None):
        self.config = config
        config.work_root.mkdir(parents=True, exist_ok=True)
        self.database = config.work_root / 'queue.sqlite3'
        self.cipher = Fernet(base64.urlsafe_b64encode(hashlib.sha256(config.token.encode()).digest()))
        self.runner = runner or Runner(config)
        self.stop = threading.Event()
        self.threads = []
        self.active = 0
        self.active_key = None
        with self.connect() as connection:
            connection.execute('CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY, spec BLOB NOT NULL, state TEXT NOT NULL)')
            connection.execute("UPDATE jobs SET state='QUEUED' WHERE state='PROCESSING'")

    def connect(self):
        return sqlite3.connect(self.database, timeout=30)

    def submit(self, spec):
        validate_spec(spec)
        encrypted = self.cipher.encrypt(json.dumps(spec).encode())
        with self.connect() as connection:
            connection.execute("INSERT OR IGNORE INTO jobs VALUES (?, ?, 'QUEUED')", (spec['jobKey'], encrypted))
        return self.snapshot(spec['jobKey'])

    def snapshot(self, key):
        with self.connect() as connection:
            row = connection.execute('SELECT state FROM jobs WHERE key=?', (key,)).fetchone()
        if row is None:
            raise KeyError(key)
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
        render_backend = self.config.render_backend
        if render_backend == 'auto':
            render_backend = 'preview'
            if os.name == 'nt':
                try:
                    import win32com.client
                    render_backend = 'office_com'
                except ImportError:
                    pass
            if render_backend == 'preview' and (shutil.which('libreoffice') or shutil.which('soffice')):
                render_backend = 'libreoffice'
        return dict(workerId=self.config.worker_id, hostname=socket.gethostname(),
                    renderBackend=render_backend,
                    lamaHealthy=lama, gpuAvailable=gpu, activeJobs=self.active)

    def backend(self, suffix, body):
        response = self.runner.client.post(self.config.backend_url.rstrip('/') + '/ppt/internal/worker/' + suffix,
            headers={'Authorization': 'Bearer ' + self.config.token,
                     'X-Worker-Id': self.config.worker_id}, json=body)
        response.raise_for_status()
        payload = response.json()
        if payload.get('code') != 200:
            raise RuntimeError('Backend rejected worker request')
        return payload.get('data', {})

    def heartbeat_loop(self):
        while not self.stop.is_set():
            try:
                self.backend('heartbeat', self.health())
                if self.active_key:
                    snapshot = self.snapshot(self.active_key)
                    self.backend('jobs/' + self.active_key + '/progress', dict(
                        workerId=self.config.worker_id, state='PROCESSING',
                        processed=snapshot.get('processed', 0), pageStages=snapshot.get('pageStages', {}), keyMetrics=[]))
            except Exception:
                pass
            self.stop.wait(15)

    def tick(self):
        with self.connect() as connection:
            row = connection.execute("SELECT key, spec FROM jobs WHERE state='QUEUED' ORDER BY rowid LIMIT 1").fetchone()
        if row is None and self.config.mode in ('pull', 'both'):
            job = self.backend('claim', {'workerId': self.config.worker_id}).get('job')
            if job:
                self.submit(job)
            return
        if row is None:
            return
        key, encrypted = row
        self.active = 1
        self.active_key = key
        with self.connect() as connection:
            connection.execute("UPDATE jobs SET state='PROCESSING' WHERE key=?", (key,))
        try:
            spec = json.loads(self.cipher.decrypt(encrypted))
            self.runner.run(spec)
        except Exception:
            # Retain the encrypted spec for checkpoint resume. Never log exception bodies.
            state = 'QUEUED'
        else:
            state = 'COMPLETE'
        finally:
            self.active = 0
            self.active_key = None
        with self.connect() as connection:
            connection.execute('UPDATE jobs SET state=? WHERE key=?', (state, key))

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
