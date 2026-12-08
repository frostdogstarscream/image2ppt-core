"""Job-local credentials and incremental usage without process environment mutation."""
from contextlib import contextmanager
from copy import deepcopy
from threading import RLock
import json
import time
import httpx
from ..model_gateway import (AmbiguousTransportError, EXCESSIVE_URL_DIAGNOSTIC, credential_scope, decode_completion, gateway,
                             extract_url_secrets, redact_transport, retry_delay)
from ..config import redact_secrets

from ..config.redact import active_pool
from ..office_host import render_preference
from ..model_protocol import PipelineError


class KeyPool:
    def __init__(self, spec, client=None):
        self.config = spec.get('modelConfig', {})
        self.keys = {role: spec.get(role + 'Keys', []) for role in ('vision', 'review')}
        self.secrets = [entry['apiKey'] for entries in self.keys.values() for entry in entries]
        bases = [self.config.get(role + 'BaseUrl', '') for role in self.keys]
        bases.extend(entry.get('baseUrl', '') for entries in self.keys.values() for entry in entries)
        self.query_tokens = tuple(token for base in bases for token in extract_url_secrets(base))
        self.metrics = {}
        self.lock = RLock()
        self.client = client

    def redact(self, message):
        if message == EXCESSIVE_URL_DIAGNOSTIC:
            return message
        with credential_scope({}, (*self.secrets, *self.query_tokens)):
            return redact_transport(redact_secrets(message, self.secrets))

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
                time.sleep(retry_delay(attempt // len(entries) - 1, (0.5, 1.0, 2.0, 4.0)))
            status = None
            success = False
            ambiguous_error = None
            tokens = 0
            error = None
            try:
                base = entry.get('baseUrl') or self.config[role + 'BaseUrl']
                request = dict(body, model=self.config[role + 'Model'])
                request['enable_thinking'] = bool(self.config.get('thinkingEnabled', False))
                kwargs = dict(json=request, headers={'Authorization': 'Bearer ' + entry['apiKey']},
                              timeout=float(self.config.get('visionTimeoutSec', 300)))
                with credential_scope({}, self.secrets):
                    response = gateway.request(base, client=self.client, **kwargs)
                status = response.status_code
                if status != 200:
                    raise ValueError(f'Model HTTP {status}')
                data = decode_completion(response)
                if any(secret and secret in json.dumps(data) for secret in self.secrets):
                    raise ValueError('Credential echo rejected')
                tokens = int((data.get('usage') or {}).get('total_tokens') or 0)
                if data['choices'][0].get('finish_reason') not in ('stop', None):
                    raise ValueError('Model response incomplete')
                success = True
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                error = self.redact(str(exc))[:500]
                if getattr(exc, 'outcome_unknown', False):
                    ambiguous_error = AmbiguousTransportError(error)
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
            if ambiguous_error is not None:
                raise ambiguous_error
            if success:
                return data
            if attempt >= len(entries) - 1 and status not in (429, 503):
                break
            if status is not None and status not in (401, 402, 403, 429) and status < 500:
                break
        failure = PipelineError(error or 'No model credentials available')
        failure.outcome_unknown = False
        raise failure from None

    def actor(self, role):
        from ..vlm_provider import OpenAICompatReviewer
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

        default_base = self.config.get(role + 'BaseUrl', '')
        actor = Actor(provider=self.config.get(role + 'Provider', 'moma'),
                     base_url=default_base,
                     api_keys=[entry['apiKey'] for entry in self.keys[role]],
                     model=self.config.get(role + 'Model', ''), session='native-worker')
        actor.review_endpoints = tuple(entry.get('baseUrl') or default_base for entry in self.keys[role])
        return actor
