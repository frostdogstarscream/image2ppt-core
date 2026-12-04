"""Job-local credentials and incremental usage without process environment mutation."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from threading import RLock
import json
import time
import httpx

active_pool = ContextVar('native_worker_key_pool', default=None)
render_preference = ContextVar('native_worker_render_preference', default='auto')


class KeyPool:
    def __init__(self, spec, client=None):
        self.config = spec.get('modelConfig', {})
        self.keys = {role: spec.get(role + 'Keys', []) for role in ('vision', 'review')}
        self.secrets = [entry['apiKey'] for entries in self.keys.values() for entry in entries]
        self.metrics = {}
        self.lock = RLock()
        self.client = client

    def redact(self, message):
        for secret in sorted(self.secrets, key=len, reverse=True):
            if secret:
                message = message.replace(secret, '[REDACTED]')
        return message

    @contextmanager
    def scope(self):
        token = active_pool.set(self)
        try:
            yield self
        finally:
            active_pool.reset(token)

    def drain(self):
        with self.lock:
            result = deepcopy(list(self.metrics.values()))
            self.metrics.clear()
            return result

    def peek(self):
        with self.lock:
            return deepcopy(list(self.metrics.values()))

    def post(self, role, body):
        error = None
        entries = self.keys[role]
        for attempt, entry in enumerate(entries * 3):
            if attempt >= len(entries):
                time.sleep(min(4.0, 0.5 * 2 ** (attempt // len(entries) - 1)))
            status = None
            success = False
            tokens = 0
            error = None
            try:
                base = entry.get('baseUrl') or self.config[role + 'BaseUrl']
                request = dict(body, model=self.config[role + 'Model'])
                request['enable_thinking'] = bool(self.config.get('thinkingEnabled', False))
                kwargs = dict(json=request, headers={'Authorization': 'Bearer ' + entry['apiKey']},
                              timeout=float(self.config.get('visionTimeoutSec', 300)))
                if self.client is not None:
                    response = self.client.post(base.rstrip('/') + '/chat/completions', **kwargs)
                else:
                    with httpx.Client(follow_redirects=False, trust_env=False) as client:
                        response = client.post(base.rstrip('/') + '/chat/completions', **kwargs)
                status = response.status_code
                if status != 200:
                    raise ValueError(f'Model HTTP {status}')
                data = response.json()
                if any(secret and secret in json.dumps(data) for secret in self.secrets):
                    raise ValueError('Credential echo rejected')
                tokens = int((data.get('usage') or {}).get('total_tokens') or 0)
                if data['choices'][0].get('finish_reason') not in ('stop', None):
                    raise ValueError('Model response incomplete')
                success = True
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                error = self.redact(str(exc))[:500]
            finally:
                with self.lock:
                    metric = self.metrics.setdefault(entry['keyId'], dict(
                        keyId=entry['keyId'], fingerprint=entry['fingerprint'], calls=0,
                        successes=0, failures=0, rateLimited=0, authFailed=0, tokens=0, lastError=None))
                    metric['calls'] += 1
                    metric['successes'] += int(success)
                    metric['failures'] += int(not success)
                    metric['rateLimited'] += int(status == 429)
                    metric['authFailed'] += int(status in (401, 402, 403))
                    metric['tokens'] += tokens
                    metric['lastError'] = error
            if success:
                return data
            if attempt >= len(entries) - 1 and status not in (429, 503):
                break
            if status is not None and status not in (401, 402, 403, 429) and status < 500:
                break
        raise RuntimeError(error or 'No model credentials available') from None

    def actor(self, role):
        from ..runtime.provider import OpenAICompatReviewer
        pool = self

        class Actor(OpenAICompatReviewer):
            def _post(self, body):
                data = pool.post(role, body)
                self.last_usage = data.get('usage')
                self.reported_model = data.get('model')
                choice = data['choices'][0]
                content = choice['message']['content']
                if isinstance(content, list):
                    content = ''.join(part if isinstance(part, str) else part.get('text', '') for part in content if isinstance(part, (str, dict)))
                return {'data': data, 'content': content, 'finish_reason': choice.get('finish_reason')}

        return Actor(provider=self.config.get(role + 'Provider', 'moma'),
                     base_url=self.config.get(role + 'BaseUrl', ''),
                     api_keys=[entry['apiKey'] for entry in self.keys[role]],
                     model=self.config.get(role + 'Model', ''), session='native-worker')
