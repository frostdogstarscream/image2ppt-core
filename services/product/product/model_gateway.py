"""Shared HTTP transport with scoped credentials, safe logs and usage accounting."""
from contextlib import contextmanager
from contextvars import ContextVar
import base64
import logging
import re
from threading import RLock
from urllib.parse import urlsplit, urlunsplit, unquote, unquote_plus
import httpx

_active_secrets = ContextVar('model_gateway_secrets', default=())
_active_collector = ContextVar('model_gateway_url_collector', default=None)
_filter_lock = RLock()
_MAX_URL_DECODE_PASSES = 64
EXCESSIVE_URL_DIAGNOSTIC = 'Transport error (diagnostic redacted due to excessive URL encoding)'


def _decode_multi(text, max_passes=3):
    for _ in range(max_passes):
        decoded = unquote_plus(text)
        if decoded == text:
            break
        text = decoded
    return text


def _decoded_forms(value, decode):
    yield value
    for _ in range(_MAX_URL_DECODE_PASSES):
        decoded = decode(value)
        if decoded == value:
            return
        yield decoded
        value = decoded


def redact_transport(value):
    collector = _active_collector.get()
    if collector is not None and collector.excessive_url_encoding:
        return EXCESSIVE_URL_DIAGNOSTIC
    text = str(value)
    if text == EXCESSIVE_URL_DIAGNOSTIC:
        return text
    secrets = sorted(set(_active_secrets.get()), key=len, reverse=True)
    def query(match):
        sensitive = {'key', 'api_key', 'apikey', 'token', 'access_token', 'secret', 'password', 'auth', 'api-key'}
        if (_decode_multi(match[2], _MAX_URL_DECODE_PASSES).lower() in sensitive
                or any(secret and secret in value for decode in (unquote, unquote_plus)
                       for value in _decoded_forms(match[3], decode) for secret in secrets)):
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
        collector = _active_collector.get()
        if collector is not None and collector.excessive_url_encoding:
            record.msg, record.args = EXCESSIVE_URL_DIAGNOSTIC, ()
            record.exc_info = record.exc_text = record.stack_info = None
            return True
        message = record.getMessage()
        if (collector is not None and message.startswith('receive_response_headers.complete ')
                and 'location' in message.lower()):
            # HTTPCore logs raw Location headers before HTTPX can expose the response or next request.
            message = 'receive_response_headers.complete [redirect headers redacted]'
        record.msg = redact_transport(message)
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


def _basic_token(parsed):
    credentials = f"{unquote(parsed.username or '')}:{unquote(parsed.password or '')}"
    return base64.b64encode(credentials.encode('utf-8')).decode('ascii')


class _RequestUrls:
    def __init__(self):
        self.secrets = set()
        self.excessive_url_encoding = False

    def collect(self, url):
        values = set()
        try:
            parsed = urlsplit(str(url))
            query = parsed.query
            parts = [parsed.netloc, *parsed.path.split('/'), parsed.fragment]
            if parsed.username is not None or parsed.password is not None:
                token = _basic_token(parsed)
                values.update((parsed.username, parsed.password, token, 'Basic ' + token))
        except ValueError:
            # Invalid authorities still need redaction before formatting the pre-send error.
            parts = [str(url)]
            query = str(url).partition('?')[2].partition('#')[0]
        for pair in query.split('&'):
            name, _, value = pair.partition('=')
            parts.append(name)
            values.add(value)
        values.update(part for part in parts if '%' in part)
        for value in filter(None, values):
            for decode in (unquote, unquote_plus):
                for decoded in _decoded_forms(value, decode):
                    self.secrets.add(decoded)
                if decode(decoded) != decoded:
                    self.excessive_url_encoding = True


def extract_url_secrets(url):
    collected = _RequestUrls()
    collected.collect(url)
    return tuple(collected.secrets)


@contextmanager
def _request_url_scope(base_url):
    collected = _RequestUrls()
    collected.collect(base_url)
    marker = _active_collector.set(collected)
    try:
        yield collected
    finally:
        _active_collector.reset(marker)


def query_secrets(base_url):
    return extract_url_secrets(base_url)


@contextmanager
def _capture_request_urls(client, collected):
    hooks = getattr(client, 'event_hooks', None)
    if not isinstance(hooks, dict):
        yield
        return
    def capture(url):
        if _active_collector.get() is collected:
            collected.collect(url)
            _active_secrets.set(tuple(collected.secrets.union(_active_secrets.get())))

    def on_request(request):
        capture(request.url)

    def on_response(response):
        if location := response.headers.get('location'):
            capture(location)

    added = {'request': on_request, 'response': on_response}
    # Replace the list so another request already iterating it can finish safely.
    with _filter_lock:
        for event, hook in added.items():
            hooks[event] = [hook, *hooks[event]]
    try:
        yield
    finally:
        with _filter_lock:
            for event, hook in added.items():
                hooks[event] = [existing for existing in hooks[event] if existing is not hook]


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


def _transport_failure(error, collected, *, dispatched):
    pre_send = (PreSendTransportError, httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout,
                httpx.UnsupportedProtocol, httpx.InvalidURL)
    kind = AmbiguousTransportError if dispatched and not isinstance(error, pre_send) else PreSendTransportError
    response = getattr(error, 'response', None)
    for owner in [error, response, *getattr(response, 'history', ())]:
        location = getattr(owner, 'headers', {}).get('location')
        if location:
            collected.collect(location)
        try:
            request = getattr(owner, 'request', None)
        except RuntimeError:  # HTTPX raises if no request was attached.
            continue
        if request is not None:
            collected.collect(request.url)
    with credential_scope({}, collected.secrets):
        message = re.sub(r'''(?i)https?://[^\s'"<>]+''', '[redacted URL]', redact_transport(error))
    return kind(message)


class ModelGateway:
    def __init__(self):
        self.lock = RLock()
        self.calls = 0
        self.tokens = 0

    def request(self, base_url, *, json, headers, client=None, client_options=None, **kwargs):
        """Own a short-lived client unless a caller supplies its existing transport."""
        with _request_url_scope(base_url) as collected, credential_scope(headers, collected.secrets):
            dispatched = False
            try:
                if client is not None:
                    return self._post(client, base_url, collected, json=json, headers=headers, **kwargs)
                options = {'trust_env': False, 'follow_redirects': False,
                           'timeout': httpx.Timeout(300, connect=20), **(client_options or {})}
                with httpx.Client(**options) as transport:
                    dispatched = True
                    return self._post(transport, base_url, collected, json=json, headers=headers, **kwargs)
            except (PreSendTransportError, AmbiguousTransportError) as error:
                failure = _transport_failure(error, collected, dispatched=error.outcome_unknown)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                failure = _transport_failure(error, collected, dispatched=dispatched)
            # Raising in the handler would retain the raw error in __context__.
            raise failure

    def post(self, client, base_url, *, json, headers, **kwargs):
        return self.request(base_url, client=client, json=json, headers=headers, **kwargs)

    def _post(self, client, base_url, collected, *, json, headers, **kwargs):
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
                has_userinfo = parsed.username is not None or parsed.password is not None
                if has_userinfo and not scoped_headers.get('authorization'):
                    outgoing_headers = {key: value for key, value in outgoing_headers.items() if key.lower() != 'authorization'}
                    outgoing_headers['Authorization'] = 'Basic ' + _basic_token(parsed)
                with credential_scope(outgoing_headers), _capture_request_urls(client, collected):
                    url = completion_url(base_url)
                    try:
                        response = client.post(url, json=json, headers=outgoing_headers, **kwargs)
                    except httpx.HTTPStatusError as error:
                        # A caller-supplied client hook may already have checked the response.
                        response = error.response
                    except Exception as error:
                        failure = _transport_failure(error, collected, dispatched=True)
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                failure = _transport_failure(error, collected, dispatched=False)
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
