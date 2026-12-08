"""Serialize cache reads and paid calls, retaining uncertain sends across process exits."""
import asyncio
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import cache
import json
import os
from pathlib import Path
import re
from stat import S_ISREG

import httpx

from .materialize import write
from .config.redact import redact_secrets
from .model_gateway import AmbiguousTransportError, PreSendTransportError, redact_transport
from .model_protocol import PipelineError
from .resource_lease import lease


class VlmReplayBlocked(AmbiguousTransportError):
    """A previous invocation may already have dispatched this request."""


_job_root = ContextVar('vlm_reservation_root', default=None)
_receipt_history = ContextVar('vlm_receipt_history', default=None)
_UNCERTAIN = ('UNKNOWN', 'UNKNOWN_IN_FLIGHT', 'RESERVED')


def job_reservation_directory(scratch):
    return scratch.parent / '.vlm-reservations' / scratch.name


def _receipt_identity(path, file_version):
    # The scope cache keys on the file version if another worker replaces a receipt.
    try:
        record = json.loads(path.read_text('utf-8-sig'))
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return None
    if isinstance(record, dict) and record.get('status') in _UNCERTAIN:
        request_hash = record.get('request_hash')
        if isinstance(request_hash, str) and re.fullmatch('[a-zA-Z0-9_-]+', request_hash):
            return request_hash, None
        return None, path.name


def _uncertain_records(scratch, read_identity):
    def scan_error(error):
        if not isinstance(error, FileNotFoundError):
            raise error

    # A directory that could not be read must not be treated as safe to delete.
    paths = (Path(folder) / name for folder, _, files in os.walk(scratch, onerror=scan_error)
             for name in files if name.lower().endswith('.json'))
    for path in paths:
        if path.parent.name == 'vlm-reservations':
            # A process may have stopped before filling in the reserved marker.
            yield path.stem, None
            continue
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        if S_ISREG(info.st_mode):
            identity = read_identity(path, (info.st_mtime_ns, info.st_size, info.st_ino))
            if identity:
                yield identity


def promote_job_reservations(scratch):
    ledger = job_reservation_directory(scratch)
    for request_hash, name in _uncertain_records(scratch, _receipt_identity):
        marker = ledger / (request_hash + '.json') if request_hash else ledger / 'legacy' / name
        if not marker.is_file():
            write(marker, {'status': 'UNKNOWN'})


@contextmanager
def vlm_reservation_scope(directory, *, legacy_root=None):
    directory = Path(directory)

    token = _job_root.set(directory)
    history_token = _receipt_history.set((legacy_root or directory.parent, cache(_receipt_identity)))
    try:
        yield
    finally:
        _receipt_history.reset(history_token)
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


def _has_uncertain_record(receipt, request_hash, reservations, scope, legacy_names):
    if any(path.is_file() for path in reservations):
        return True
    names = {receipt.name, *legacy_names}
    if scope is not None:
        # A pre-upgrade worker may have visited another page or batch directory first.
        if any((scope / 'legacy' / name).is_file() for name in names):
            return True
        for previous_hash, previous_name in _uncertain_records(*_receipt_history.get()):
            if previous_hash == request_hash or previous_name in names:
                return True
    for name in names:
        path = receipt.parent / name
        if path.is_file():
            record = json.loads(path.read_text('utf-8'))
            if record.get('status') in _UNCERTAIN and record.get('request_hash', request_hash) == request_hash:
                return True
    return False


@contextmanager
def cached_vlm_request(receipt: Path, request_hash: str, *, legacy_names=()):
    """Hold the per-request lock through publication of the caller's final receipt."""
    local = receipt.parent / 'vlm-reservations'
    scope = _job_root.get()
    directories = sorted({path.resolve() for path in (local, scope or local)})
    reservations = [directory / (request_hash + '.json') for directory in directories]
    with ExitStack() as locks:
        for directory in directories:
            locks.enter_context(lease(request_hash, root=directory))
        answered = False

        def dispatch(function, *args):
            nonlocal answered
            if not answered and _has_uncertain_record(receipt, request_hash, reservations, scope, legacy_names):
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
            except BaseException as error:
                for path in reservations:
                    write(path, {'status': 'UNKNOWN'})
                try:
                    args = tuple(arg if type(arg) in (type(None), bool, int, float)
                                 else redact_transport(redact_secrets(str(arg)))
                                 for arg in error.args)
                    sanitized_error = type(error)(*args)
                except BaseException:
                    sanitized_error = asyncio.CancelledError()
                sanitized_error.__cause__ = sanitized_error.__context__ = None
                sanitized_error.__suppress_context__ = True
            else:
                answered = True
                return result
            # Keep raw transport/actor exceptions out of the public exception chain.
            raise sanitized_error from None

        yield dispatch
        if answered:
            for path in reservations:
                path.unlink()
