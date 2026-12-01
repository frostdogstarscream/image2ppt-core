"""Environment configuration; secrets are deliberately excluded from repr."""
import json
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Config:
    mode: str = 'pull'
    backend_url: str = 'http://127.0.0.1:53192/image2ppt'
    token: str = field(default='', repr=False)
    worker_id: str = field(default_factory=lambda: f'{socket.gethostname()}-{os.getpid()}')
    work_root: Path = Path('./outputs/native-worker-jobs')
    render_backend: str = 'auto'
    port: int = 8775

    @classmethod
    def from_env(cls):
        values = {}
        config_file = os.environ.get('IMAGE2PPT_WORKER_CONFIG')
        if config_file:
            values.update(json.loads(Path(config_file).read_text('utf-8')))
        names = {'mode': 'WORKER_MODE', 'backend_url': 'BACKEND_URL', 'token': 'WORKER_TOKEN',
                 'worker_id': 'WORKER_ID', 'work_root': 'WORK_ROOT',
                 'render_backend': 'RENDER_BACKEND', 'port': 'WORKER_PORT'}
        for name, suffix in names.items():
            if 'IMAGE2PPT_' + suffix in os.environ:
                values[name] = os.environ['IMAGE2PPT_' + suffix]
        if 'work_root' in values:
            values['work_root'] = Path(values['work_root'])
        if 'port' in values:
            values['port'] = int(values['port'])
        result = cls(**values)
        if result.mode not in ('pull', 'push', 'both'):
            raise ValueError('Invalid worker mode')
        if result.render_backend not in ('auto', 'office_com', 'libreoffice', 'preview'):
            raise ValueError('Invalid render backend')
        if not result.token:
            raise ValueError('IMAGE2PPT_WORKER_TOKEN is required')
        return result
