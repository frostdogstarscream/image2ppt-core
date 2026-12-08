"""OpenCode Go reviewer using the OpenAI-compatible multimodal request format."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import uuid
from contextvars import ContextVar
_profile = ContextVar("go_profile", default={})
import httpx
from .model_gateway import gateway


def load_profile(path):
    """Read an explicitly selected Windows DPAPI profile without copying its key."""
    path=Path(path).resolve();profile=json.loads(path.read_text(encoding='utf-8-sig'))
    if profile.get('provider')!='opencode_go' or profile.get('base_url')!='https://opencode.ai/inference/go/openai/v1':
        raise ValueError('unsupported OpenCode Go profile')
    file=(path.parent/profile['encrypted_key_file']).resolve()
    if not file.is_relative_to(path.parent):raise ValueError('credential path outside profile')
    env=os.environ.copy();env['IMAGE2PPT_DPAPI_FILE']=str(file)
    command="$ErrorActionPreference='Stop'; $s=ConvertTo-SecureString ([IO.File]::ReadAllText($env:IMAGE2PPT_DPAPI_FILE).Trim()); try { [Console]::Write([Net.NetworkCredential]::new('', $s).Password) } finally { $s.Dispose() }"
    shell=shutil.which('pwsh') or 'powershell.exe'
    result=subprocess.run([shell,'-NoProfile','-NonInteractive','-Command',command],env=env,
                          capture_output=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode or not result.stdout:raise RuntimeError('OpenCode Go credential unavailable')
    _profile.set(dict(api_key=result.stdout.decode('utf-8').strip(), base_url=profile['base_url'], model=profile['model']))



class GoProvider:
    """Compatibility client using the shared native VLM transport."""
    def __init__(self, session):
        from .vlm_provider import OpenAICompatReviewer
        profile = _profile.get()
        self.actor = OpenAICompatReviewer(
            provider='opencode_go',
            base_url=profile.get('base_url') or os.environ.get('OPENCODE_GO_BASE_URL', 'https://opencode.ai/inference/go/openai/v1'),
            api_keys=[profile.get('api_key') or os.environ.get('OPENCODE_GO_API_KEY', '')],
            model=profile.get('model') or os.environ.get('OPENCODE_GO_MODEL', 'deepseek-v4.1-flash'),
            session=str(session))

    def ask(self, system, context, images, contract):
        result = self.actor.ask(system, context, images, contract)
        self.last_usage = self.actor.last_usage
        self.reported_model = self.actor.reported_model
        return result
