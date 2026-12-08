# image2PPT

The automatic product uses the Native 2.5D Synthesis Engine: `product.native_synthesis` and `product.native_worker`. Submit images to `/api/v1/jobs` (default `native_synthesis`; `opencode` compatibility alias).

See [architecture and engineering rules](AGENTS.md), [product architecture](services/product/NATIVE_SYNTHESIS.md), and [compiler protocol](skills/image2ppt/references/slideir.md).

Use `./image2ppt.ps1 test` on Windows or `./image2ppt.sh test` in bash. Compile authored SlideIR with `compile` and assemble decks with `compose`.

Gen 0–6 pipelines are archived at local tag `archive/pre-m7-legacy`. Historical originals and outputs remain preserved. GPU microservices remain independent of the synthesis engine.
