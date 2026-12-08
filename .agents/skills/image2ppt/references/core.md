# Compiler and native product entry points

Use `./image2ppt.ps1 doctor|test|demo` on Windows, or `./image2ppt.sh` in bash. Preserve the PowerShell UTF-8 BOM.

Compile authored SlideIR using `compile`, assemble multiple pages using `compose`, and inspect actual output previews. The compiler contract is `slideir.md`.

Automatic reconstruction belongs to `product.native_synthesis` and `product.native_worker`; see `native-product.md`. Historical replay, regress and resume orchestration from the retired Python prototype is archived under `archive/pre-m7-legacy` and is not an active production entry point.
