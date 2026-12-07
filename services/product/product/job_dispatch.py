"""Select an execution engine without importing comparison engines eagerly."""
import json
import sys
from pathlib import Path
from .materialize import write, digest

def mode(value='parallel_review'):
    if value not in ('parallel_review','parallel_shadow','parallel_auto'):raise ValueError('serial and unknown modes are not supported')
    if value=='parallel_auto':raise ValueError('parallel_auto release qualification has not passed')
    return value


def strategy(value='default'):
    if value in ('default','auto'):return 'auto'
    if value not in ('off','alpha','sam3','sam3.1'):raise ValueError('unknown asset strategy')
    return value


def run(job):
    job = Path(job)
    request = json.loads((job / 'request.json').read_text(encoding='utf-8'))
    engine = request.get('orchestrator', 'pipeline')
    if engine == 'opencode':
        from .runtime.runner import run as run_agent
        return run_agent(job)
    if engine == 'native_synthesis':
        from .native_synthesis.pipeline import reconstruct_deck_native
        delivery = job / 'delivery'
        delivery.mkdir(exist_ok=True)
        result = reconstruct_deck_native([job / 'inputs' / name for name in request['sources']], delivery)
        result.update(status='REVIEW_REQUIRED', human_acceptance=False,
                      artifacts={p.name: digest(p) for p in delivery.iterdir() if p.is_file()})
        write(job / 'result.json', result)
        return result
    from .parallel_pipeline import run as run_parallel
    return run_parallel(job)

if __name__ == '__main__':
    try:
        run(sys.argv[1])
    except Exception as error:
        write(Path(sys.argv[1]) / 'result.json', {'status': 'FAILED', 'error': type(error).__name__})
        raise SystemExit(1) from None
