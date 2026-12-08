# Native 2.5D Synthesis Engine

The production API (`/api/v1/jobs`) dispatches to `product.native_synthesis.reconstruct_deck_native`. Its default engine is `native_synthesis`; `opencode` is accepted only as an alias. `product.native_worker` supplies durable page execution and reuse.

See [architecture](NATIVE_SYNTHESIS.md) and the repository [engineering rules](../../AGENTS.md). Start the local API with `python services/product/launch.py`; use `python -m product.native_synthesis doctor` and `build` with `services/product` on PYTHONPATH for native diagnostics and reconstruction.

ModelGateway, OfficeHost and svg_ooxml are the shared infrastructure boundaries. Asset adapters are in `product/adapters`. GPU microservices remain independent and are not stopped or redeployed by source cleanup.

Retired Gen 0–6 sources and their historical instructions are recoverable from local tag `archive/pre-m7-legacy`. Historical acceptance notes describe their own archived builds and do not qualify the current engine.
