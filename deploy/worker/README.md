# Native worker deployment

The same entrypoint runs on Windows or Linux. Install the product requirements and
`cryptography`; configure `IMAGE2PPT_WORKER_TOKEN` identically to Java. Do not commit
the real `.env`. The SQLite queue encrypts job specifications with a key derived from
this token, so retain the token when restarting a worker with queued jobs.

Windows PowerShell, from the repository root:

```powershell
$env:IMAGE2PPT_WORKER_CONFIG='D:/worker/windows.json'; python services/product/run_native_worker.py
```

The optional JSON file accepts `mode`, `backend_url`, `token`, `worker_id`,
`work_root`, `render_backend`, and `port`. Environment variables override JSON.
Changing that single config path switches deployment profiles. `auto` tries Office
on Windows and uses compiler PNG previews elsewhere; `preview` skips final Office.

Linux GPU host: install Docker and NVIDIA Container Toolkit, copy `.env.example`
to `.env`, and change `IMAGE2PPT_BACKEND_URL` to the Java host's reachable address.

```sh
docker compose --env-file deploy/worker/.env -f deploy/worker/docker-compose.gpu.yml up -d --build
```

The existing compiler requires a platform-compatible `@oai/artifact-tool` runtime
and the presentation validation skill. These licensed dependencies are not fetched
from public npm. Mount them under `WORKER_RUNTIME_DIR`, with `node_modules` inside,
and supply the existing compiler's `runtime.local.json` with `node_modules` set to
`/runtime/node_modules`, `python` to `/opt/venv/bin/python`, and
`presentations_skill` to the mounted skill directory. OCR/model service manifests
and LaMa services must likewise be configured as in the native synthesis runtime.
The image installs CUDA support; it does not bundle model weights or start LaMa.

All push routes require the shared Bearer token, including health. Relative file
URLs retain the configured Java context path. Jobs are processed serially; both
modes feed one queue. Keep one worker process per durable workspace.
