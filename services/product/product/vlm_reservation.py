"""Serialize cache reads and paid calls, retaining uncertain sends across process exits."""
from contextlib import contextmanager
import json
from pathlib import Path

import httpx

from .materialize import write
from .model_gateway import AmbiguousTransportError, PreSendTransportError
from .model_protocol import PipelineError
from .resource_lease import lease


class VlmReplayBlocked(AmbiguousTransportError):
    """A previous invocation may already have dispatched this request."""


@contextmanager
def cached_vlm_request(receipt: Path, request_hash: str):
    """Hold the per-request lock through publication of the caller's final receipt."""
    directory = receipt.parent / 'vlm-reservations'
    reservation = directory / (request_hash + '.json')
    with lease(request_hash, root=directory):
        answered = False

        def dispatch(function, *args):
            nonlocal answered
            prior_unknown = reservation.exists()
            if not answered and not prior_unknown and receipt.is_file():
                prior_status = json.loads(receipt.read_text('utf-8')).get('status')
                prior_unknown = prior_status in ('UNKNOWN', 'UNKNOWN_IN_FLIGHT', 'RESERVED')
            if not answered and prior_unknown:
                # Includes a RESERVED record left behind by forceful process termination.
                write(reservation, {'status': 'UNKNOWN'})
                raise VlmReplayBlocked('Previous VLM dispatch has an unknown outcome')
            write(reservation, {'status': 'RESERVED'})
            answered = False
            try:
                result = function(*args)
            except BaseException as error:
                known = isinstance(error, (PreSendTransportError, httpx.HTTPStatusError, PipelineError,
                                           ValueError, KeyError, IndexError))
                if known and not getattr(error, 'outcome_unknown', False):
                    reservation.unlink()
                    raise
                write(reservation, {'status': 'UNKNOWN'})
                if getattr(error, 'outcome_unknown', False) or not isinstance(error, Exception):
                    raise
            else:
                answered = True
                return result
            # Keep raw transport/actor exceptions out of the public exception chain.
            raise AmbiguousTransportError('VLM dispatch interrupted before its outcome was recorded')

        yield dispatch
        if answered:
            reservation.unlink()
