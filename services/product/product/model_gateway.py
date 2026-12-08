"""Shared HTTP transport with scoped credentials, safe logs and usage accounting."""
from contextlib import contextmanager
from contextvars import ContextVar
import base64
import logging
import re
from threading import RLock
from urllib.parse import parse_qsl, urlsplit, urlunsplit, unquote, unquote_plus
import httpx

_active_secrets = ContextVar('model_gateway_secrets', default=())
_filter_lock = RLock()


def _decode_multi(text, max_passes=3):
    for _ in range(max_passes):
        decoded = unquote_plus(text)
        if decoded == text:
            break
        text = decoded
    return text


def redact_transport(value):
    text = str(value)
    secrets = sorted(set(_active_secrets.get()), key=len, reverse=True)
    def query(match):
        sensitive = {'key', 'api_key', 'apikey', 'token', 'access_token', 'secret', 'password', 'auth', 'api-key'}
        decoded_value = _decode_multi(match[3])
        if (_decode_multi(match[2]).lower() in sensitive
                or any(secret and secret in decoded_value for secret in secrets)):
            return match[1] + match[2] + '=***'
        return match[0]
    text = re.sub(r"([?&])([^=?&\s\"']+)=([^&\s\"']+)", query, text)
    for secret in secrets:
        if secret:
            characters = []
            for character in secret:
                if character == ' ':
                    characters.append(r'(?: |\+|%(?:25){0,2}20)')
                else:
                    encoded = ''.join(rf'%(?:25){{0,2}}{byte:02x}' for byte in character.encode('utf-8'))
                    characters.append('(?:' + re.escape(character) + '|' + encoded + ')')
            pattern = re.compile(''.join(characters), re.IGNORECASE)
            text = pattern.sub('***', text)
    text = re.sub(r'(?i)(https?://)[^/\s@]+@', r'\1***@', text)
    text = re.sub(r"(?i)(bearer\s+)[^\s\"']+", r'\1***', text)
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
        previous = logging.getLogRecordFactory()
        if not getattr(previous, '_image2ppt_transport_redactor', False):
            # Parent logger filters do not run for dynamically created children.
            def factory(*args, **kwargs):
                record = previous(*args, **kwargs)
                if record.name in ('httpx', 'httpcore') or record.name.startswith(('httpx.', 'httpcore.')):
                    TransportLogFilter().filter(record)
                return record
            factory._image2ppt_transport_redactor = True
            logging.setLogRecordFactory(factory)
        names = {'httpx', 'httpcore', 'httpcore.connection', 'httpcore.http11',
                 'httpcore.http2', 'httpcore.proxy', 'httpcore.socks', 'httpcore.connection_pool'}
        names.update(name for name in list(logging.Logger.manager.loggerDict) if name.startswith(('httpx.', 'httpcore.')))
        for name in names:
            logger = logging.getLogger(name)
            if not any(isinstance(item, TransportLogFilter) for item in logger.filters):
                logger.addFilter(TransportLogFilter())


@contextmanager
def credential_scope(headers, secrets=()):
    values = tuple(str(value) for key, value in headers.items()
                   if any(word in key.lower() for word in ('authorization', 'key', 'token', 'secret')))
    tokens = tuple(value[7:] for value in values if value.lower().startswith('bearer '))
    marker = _active_secrets.set((*_active_secrets.get(), *values, *tokens, *secrets))
    try:
        install_log_filters()
        yield
    finally:
        _active_secrets.reset(marker)


def query_secrets(base_url):
    try:
        query = urlsplit(str(base_url)).query
    except ValueError:
        # Invalid authorities still need redaction before the pre-send error is formatted.
        query = str(base_url).partition('?')[2].partition('#')[0]
    return tuple(value for _, value in parse_qsl(query) if value)


def decode_completion(response):
    """An invalid HTTP 200 envelope is a received response and can be retried."""
    try:
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get('choices'), list):
            raise ValueError
        choice = data['choices'][0]
        if not isinstance(choice, dict) or not isinstance(choice['message'], dict):
            raise ValueError
        content = choice['message']['content']
        if not isinstance(content, (str, list)):
            raise ValueError
        if isinstance(content, list) and any(isinstance(part, dict) and not isinstance(part.get('text', ''), str)
                                             for part in content):
            raise ValueError
        if data.get('usage') is not None:
            if not isinstance(data['usage'], dict):
                raise ValueError
            int(data['usage'].get('total_tokens') or 0)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        pass
    else:
        return data
    raise ValueError('Invalid model HTTP 200 response structure')


def completion_url(base_url):
    parsed = urlsplit(str(base_url))
    # Validate the port before any HTTP library can format/log the original URL.
    parsed.port
    authority = parsed.netloc.rsplit('@', 1)[-1]
    return urlunsplit((parsed.scheme, authority, parsed.path.rstrip('/') + '/chat/completions',
                       parsed.query, parsed.fragment))


class PreSendTransportError(httpx.TransportError):
    outcome_unknown = False


class AmbiguousTransportError(httpx.TransportError):
    outcome_unknown = True


def _transport_failure(error, *, dispatched):
    pre_send = (PreSendTransportError, httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout,
                httpx.UnsupportedProtocol, httpx.InvalidURL)
    kind = AmbiguousTransportError if dispatched and not isinstance(error, pre_send) else PreSendTransportError
    message = re.sub(r'''(?i)https?://[^\s'"<>]+''', '[redacted URL]', redact_transport(error))
    return kind(message)


class ModelGateway:
    def __init__(self):
        self.lock = RLock()
        self.calls = 0
        self.tokens = 0

    def request(self, base_url, *, json, headers, client=None, client_options=None, **kwargs):
        """Own a short-lived client unless a caller supplies its existing transport."""
        with credential_scope(headers, query_secrets(base_url)):
            dispatched = False
            try:
                if client is not None:
                    return self.post(client, base_url, json=json, headers=headers, **kwargs)
                options = {'trust_env': False, 'follow_redirects': False,
                           'timeout': httpx.Timeout(300, connect=20), **(client_options or {})}
                with httpx.Client(**options) as transport:
                    dispatched = True
                    return self.post(transport, base_url, json=json, headers=headers, **kwargs)
            except (PreSendTransportError, AmbiguousTransportError) as error:
                failure = _transport_failure(error, dispatched=error.outcome_unknown)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                failure = _transport_failure(error, dispatched=dispatched)
            # Raising in the handler would retain the raw error in __context__.
            raise failure

    def post(self, client, base_url, *, json, headers, **kwargs):
        with credential_scope(headers, query_secrets(base_url)):
            return self._post(client, base_url, json=json, headers=headers, **kwargs)

    def _post(self, client, base_url, *, json, headers, **kwargs):
        with self.lock:
            self.calls += 1
        client_headers = getattr(client, 'headers', {})
        scoped_headers = httpx.Headers(client_headers) if isinstance(client_headers, (dict, httpx.Headers)) else httpx.Headers()
        scoped_headers.update(headers)
        outgoing_headers = dict(headers)
        failure = None
        with credential_scope(scoped_headers):
            try:
                parsed = urlsplit(str(base_url))
                password = unquote(parsed.password or '')
                user = unquote(parsed.username or '')
                url_secrets = ()
                has_userinfo = parsed.username is not None or parsed.password is not None
                if has_userinfo:
                    basic_token = base64.b64encode(f'{user}:{password}'.encode('utf-8')).decode('ascii')
                    url_secrets = (password, basic_token)
                if has_userinfo and not scoped_headers.get('authorization'):
                    outgoing_headers = {key: value for key, value in outgoing_headers.items() if key.lower() != 'authorization'}
                    outgoing_headers['Authorization'] = 'Basic ' + basic_token
                with credential_scope(outgoing_headers, url_secrets):
                    url = completion_url(base_url)
                    try:
                        response = client.post(url, json=json, headers=outgoing_headers, **kwargs)
                    except httpx.HTTPStatusError as error:
                        # A caller-supplied client hook may already have checked the response.
                        response = error.response
                    except Exception as error:
                        failure = _transport_failure(error, dispatched=True)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                failure = _transport_failure(error, dispatched=False)
        if failure is not None:
            raise failure
        with self.lock:
            if response.status_code == 200:
                try:
                    data = response.json()
                    self.tokens += int((data.get('usage') or {}).get('total_tokens') or 0)
                except (ValueError, TypeError, AttributeError, OverflowError):
                    pass
        return response


install_log_filters()
gateway = ModelGateway()


def retry_delay(attempt, waits):
    """Return the configured retry delay, preserving each caller's retry policy."""
    return waits[min(attempt, len(waits) - 1)]
