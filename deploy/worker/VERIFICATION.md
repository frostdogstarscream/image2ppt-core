# Phase-2 worker verification

The worker uses the existing native synthesis pipeline and fixed compiler. No files
under `scripts/` were changed. Pull and Push share the SQLite queue and Runner;
specifications containing credentials are encrypted at rest. Vision and review
credentials are selected through context-local provider hooks.

Validated on Windows with Python and the installed compiler runtime:

```text
python -m pytest services/product/tests/test_native_worker_phase2.py services/product/tests/test_native_scenery_shells.py services/product/tests/test_scorecard.py -q
37 passed
```

The worker tests compile real PPTX files and count their slide XML parts. They cover
bundle roundtrip including a source image and clean plate, zip-slip rejection,
three-page checkpoint resume, two-page selected regeneration, failed regeneration
retaining the previous slide, ordered 429/401/200 key failover and token counters,
encrypted queue storage, authenticated Push endpoints, idempotent submission, and
Pull heartbeat/claim/progress/completion against an in-process HTTP transport.
Reconstruction in these tests is a deterministic fixture, not a live model result.

Compose configuration validation passed using `.env.example`. Docker image build
and GPU execution were not run: the local Docker Linux engine pipe was absent.
The deployment requires externally supplied platform-compatible artifact runtime,
presentation validation skill, OCR manifest and configured model services. Live
Java integration, real model calls, Office visual/editing acceptance, and Linux GPU
acceptance remain deployment checks. The requested sub-100ms/sub-50ms timings have
not been established for customer-size bundles or real network transfers.

The fixed compiler accepts only contained relative asset paths. Restored bundles
therefore use `assets/<sha256>.<extension>` relative to their restored `slideir.json`;
the files are materialized under the target page directory. This preserves direct
compilation while making the bundle independent of its original workspace.

The backend contract treats key metrics as deltas but supplies no receipt ID or
deduplication key for progress calls. Normal acknowledged calls send each delta
once. An interrupted HTTP response cannot establish whether Java applied a delta;
exactly-once accounting across that ambiguity requires a backend receipt protocol.
Job completion is persisted before sending and retried from the persisted result.
