"""Serialize cache reads and paid calls, retaining uncertain sends across process exits."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import json
from pathlib import Path

import httpx

from .materialize import write
from .config.redact import redact_secrets
from .model_gateway import AmbiguousTransportError, PreSendTransportError, redact_transport
from .model_protocol import PipelineError
from .resource_lease import lease


class VlmReplayBlocked(AmbiguousTransportError):
    """A previous invocation may already have dispatched this request."""


_job_root = ContextVar('vlm_reservation_root', default=None)


@contextmanager
def vlm_reservation_scope(directory):
    token = _job_root.set(Path(directory))
    try:
        yield
    finally:
        _job_root.reset(token)


def _clean_failure(error, known):
    message = redact_transport(redact_secrets(str(error)))
    if not known and not getattr(error, 'outcome_unknown', False):
        return AmbiguousTransportError(message or 'Unknown VLM dispatch outcome')
    try:
        if isinstance(error, httpx.HTTPStatusError):
            request = httpx.Request('POST', '/')
            response = httpx.Response(error.response.status_code, request=request)
            clean = httpx.HTTPStatusError(message, request=request, response=response)
        else:
            clean = type(error)(message)
    except Exception:
        # Never copy constructor arguments such as raw documents or HTTP requests.
        if getattr(error, 'outcome_unknown', False):
            clean = AmbiguousTransportError(message)
        elif isinstance(error, ValueError):
            clean = ValueError(message)
        else:
            clean = PipelineError(message)
    if hasattr(error, 'outcome_unknown'):
        clean.outcome_unknown = error.outcome_unknown
    if getattr(error, 'transport_detail', None):
        clean.transport_detail = redact_transport(redact_secrets(str(error.transport_detail)))
    clean.__cause__ = clean.__context__ = None
    return clean


@contextmanager
def cached_vlm_request(receipt: Path, request_hash: str):
    """Hold the per-request lock through publication of the caller's final receipt."""
    local = receipt.parent / 'vlm-reservations'
    directories = sorted({path.resolve() for path in (local, _job_root.get() or local)})
    reservations = [directory / (request_hash + '.json') for directory in directories]
    with ExitStack() as locks:
        for directory in directories:
            locks.enter_context(lease(request_hash, root=directory))
        answered = False

        def dispatch(function, *args):
            nonlocal answered
            prior_unknown = any(path.exists() for path in reservations)
            if not answered and not prior_unknown and receipt.is_file():
                prior_status = json.loads(receipt.read_text('utf-8')).get('status')
                prior_unknown = prior_status in ('UNKNOWN', 'UNKNOWN_IN_FLIGHT', 'RESERVED')
            if not answered and prior_unknown:
                # Includes a RESERVED record left behind by forceful process termination.
                for path in reservations:
                    write(path, {'status': 'UNKNOWN'})
                raise VlmReplayBlocked('Previous VLM dispatch has an unknown outcome')
            for path in reservations:
                write(path, {'status': 'RESERVED'})
            answered = False
            try:
                result = function(*args)
            except Exception as error:
                known = (getattr(error, 'outcome_unknown', None) is False or
                         isinstance(error, (PreSendTransportError, httpx.HTTPStatusError, PipelineError,
                                            ValueError, KeyError, IndexError)))
                if known and not getattr(error, 'outcome_unknown', False):
                    for path in reservations:
                        path.unlink()
                else:
                    for path in reservations:
                        write(path, {'status': 'UNKNOWN'})
                sanitized_error = _clean_failure(error, known)
            except BaseException:
                for path in reservations:
                    write(path, {'status': 'UNKNOWN'})
                raise
            else:
                answered = True
                return result
            # Keep raw transport/actor exceptions out of the public exception chain.
            raise sanitized_error from None

        yield dispatch
        if answered:
            for path in reservations:
                path.unlink()
