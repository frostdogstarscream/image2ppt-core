"""Shared request transport; credentials belong to each call, never the process."""
from threading import RLock
import httpx

class ModelGateway:
    def __init__(self):
        self.lock = RLock()
        self.calls = 0
        self.tokens = 0

    def request(self, base_url, *, json, headers, client=None, client_options=None, **kwargs):
        """Own a short-lived client unless a caller supplies its existing transport."""
        if client is not None:
            return self.post(client, base_url, json=json, headers=headers, **kwargs)
        options = {'trust_env': False, 'follow_redirects': False,
                   'timeout': httpx.Timeout(300, connect=20), **(client_options or {})}
        with httpx.Client(**options) as transport:
            return self.post(transport, base_url, json=json, headers=headers, **kwargs)

    def post(self, client, base_url, *, json, headers, **kwargs):
        with self.lock:
            self.calls += 1
        try:
            response = client.post(base_url.rstrip('/') + '/chat/completions',
                                   json=json, headers=headers, **kwargs)
        except httpx.HTTPError as error:
            # Do not retain the original exception (it may contain Authorization).
            if isinstance(error, httpx.RequestError):
                raise type(error)(type(error).__name__ + ': credential_redacted') from None
            raise httpx.TransportError(type(error).__name__ + ': credential_redacted') from None
        with self.lock:
            if response.status_code == 200:
                try:
                    data = response.json()
                    self.tokens += int((data.get('usage') or {}).get('total_tokens') or 0)
                except (ValueError, TypeError, AttributeError):
                    pass
        return response

gateway = ModelGateway()

def retry_delay(attempt, waits):
    """Return the configured retry delay, preserving each caller's retry policy."""
    return waits[min(attempt, len(waits) - 1)]
