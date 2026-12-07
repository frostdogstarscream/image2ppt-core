"""Shared HTTP transport with scoped credentials, safe logs and usage accounting."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import re
from threading import RLock
from urllib.parse import urlsplit, urlunsplit
import httpx

_active_secrets = ContextVar('model_gateway_secrets', default=())
_filter_lock = RLock()


def redact_transport(value):
    text = str(value)
    text = re.sub(r'(?i)(https?://)[^/\s@]+@', r'\1***@', text)
    text = re.sub(r'(?i)([?&](?:key|api_key|token|secret|access_token)=)[^&\s\"\']+', r'\1***', text)
    text = re.sub(r'(?i)(bearer\s+)[^\s\"\']+', r'\1***', text)
    for secret in sorted(set(_active_secrets.get()), key=len, reverse=True):
        if secret:
            text = text.replace(secret, '***')
    return text


class TransportLogFilter(logging.Filter):
    def filter(self, record):
        record.msg = redact_transport(record.getMessage())
        record.args = ()
        if record.exc_info:
            record.exc_text = redact_transport(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        if record.stack_info:
            record.stack_info = redact_transport(record.stack_info)
        return True


def install_log_filters():
    with _filter_lock:
        names = {'httpx', 'httpcore', 'httpcore.connection', 'httpcore.http11',
                 'httpcore.http2', 'httpcore.proxy', 'httpcore.socks', 'httpcore.connection_pool'}
        names.update(name for name in logging.Logger.manager.loggerDict if name.startswith(('httpx.', 'httpcore.')))
        for name in names:
            logger = logging.getLogger(name)
            if not any(isinstance(item, TransportLogFilter) for item in logger.filters):
                logger.addFilter(TransportLogFilter())


@contextmanager
def credential_scope(headers):
    values = tuple(str(value) for key, value in headers.items()
                   if any(word in key.lower() for word in ('authorization', 'key', 'token', 'secret')))
    tokens = tuple(value[7:] for value in values if value.lower().startswith('bearer '))
    marker = _active_secrets.set((*_active_secrets.get(), *values, *tokens))
    try:
        install_log_filters()
        yield
    finally:
        _active_secrets.reset(marker)


def completion_url(base_url):
    parsed = urlsplit(str(base_url))
    # Validate the port before any HTTP library can format/log the original URL.
    parsed.port
    authority = parsed.netloc.rsplit('@', 1)[-1]
    return urlunsplit((parsed.scheme, authority, parsed.path.rstrip('/') + '/chat/completions',
                       parsed.query, parsed.fragment))


class ModelGateway:
    def __init__(self):
        self.lock = RLock()
        self.calls = 0
        self.tokens = 0

    def request(self, base_url, *, json, headers, client=None, client_options=None, **kwargs):
        """Own a short-lived client unless a caller supplies its existing transport."""
        with credential_scope(headers):
            try:
                if client is not None:
                    return self.post(client, base_url, json=json, headers=headers, **kwargs)
                options = {'trust_env': False, 'follow_redirects': False,
                           'timeout': httpx.Timeout(300, connect=20), **(client_options or {})}
                with httpx.Client(**options) as transport:
                    return self.post(transport, base_url, json=json, headers=headers, **kwargs)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                raise httpx.TransportError(redact_transport(error)) from None

    def post(self, client, base_url, *, json, headers, **kwargs):
        with self.lock:
            self.calls += 1
        client_headers = getattr(client, 'headers', {})
        scoped_headers = dict(client_headers) if isinstance(client_headers, (dict, httpx.Headers)) else {}
        scoped_headers.update(headers)
        with credential_scope(scoped_headers):
            try:
                response = client.post(completion_url(base_url), json=json, headers=headers, **kwargs)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                raise httpx.TransportError(redact_transport(error)) from None
        with self.lock:
            if response.status_code == 200:
                try:
                    data = response.json()
                    self.tokens += int((data.get('usage') or {}).get('total_tokens') or 0)
                except (ValueError, TypeError, AttributeError):
                    pass
        return response


install_log_filters()
gateway = ModelGateway()


def retry_delay(attempt, waits):
    """Return the configured retry delay, preserving each caller's retry policy."""
    return waits[min(attempt, len(waits) - 1)]
