# image2PPT

**image2PPT** converts slide screenshots into **2.5D layered, natively editable PPTX** files backed by a deterministic Node/`@oai/artifact-tool` + OOXML compiler (`SlideIR/0.1`) and the automated OpenCode product mainline (`services/product/`).

## 核心架构

1. **固定编译与 OOXML 协议层（`scripts/` + SlideIR）**
   - 入口：`.\image2ppt.ps1`（PowerShell，**必须保留 UTF-8 BOM**）及 bash 转发脚本 `./image2ppt.sh`。
   - 支持原生文本框（流式换行、`paragraph.bullet` 原生 `<a:buChar>`）、原生形状（`rect`、`roundRect`、`ellipse`、`line`、`arrow`、`chevron`、`homePlate`、`snip1Rect`、`round2SameRect`、`round2DiagRect`、`adj_px` 调节手柄、线性多段渐变与阴影）、原生图表/表格、透明贴图与**嵌套可拆解 `<p:grpSp>` 分组**（移除 `noGrp="1"` 锁定）。
   - 协议规范见 [SlideIR 协议](skills/image2ppt/references/slideir.md)。

2. **OpenCode 全自动 2.5D 主线（`services/product/`）**
   - 详见 [OpenCode 运行手册](services/product/OPENCODE_RUNTIME.md) 与 [运行时技能](skills/image2ppt-runtime/SKILL.md)。
   - **语义感知与排版规整**：Local OCR + 单字图标误识拦截 + VLM 字形核验纠偏（`parse_page_structure`） + 兄弟节点描边密度加粗投票 + 容器对称居中 + 长句/双行卡头合并。
   - **全局兜底与 2.5D 无孔分层**：Pass 1 阻断的非 Logo/非内嵌大屏文本自动进入全局 Voronoi 洁净底板兜底（`parallel_candidate_stage`）；容器与插图严格隔离上层文字掩码（禁止文字打洞），`extract_rgba` 保留实心 `alpha=255` 内核与 1-2px 边缘反混合；同构行/列卡片样式统一并自动成组（嵌套 `<p:grpSp>`）。
   - **独立质检门禁（`configs/fidelity_tolerance.json` + `scorecard.py`）**：强制检查真实 PowerPoint 移动/删除/重开残余，并在 `PageScorecard/1` 中统计 `exploded_view` 拆解炸开指标（零 `text_punch_hole`、零 `ghost_png`、零 `noGrp="1"`、非 Logo/非内嵌 UI 文本召回率 `>= 95%`）。

## 快速命令

```powershell
# 核心编译器与协议校验
.\image2ppt.ps1 doctor
.\image2ppt.ps1 demo
node scripts/check_demo.mjs
.\image2ppt.ps1 test

# 产品单元测试（Windows 下需将 basetemp 放在工作区内）
$env:PYTHONPATH="$PWD/services/product;$PWD/ppt-rebuild/src"
pytest ppt-rebuild/tests services/product/tests -q --basetemp "$PWD/.build/pytest_tmp"

# 同步代码到 4090 并提交基准/客户端任务
python scripts/sync_to_4090.py
python services/product/opencode_client.py --profile .runtime/opencode-client.dpapi submit input.png --goal "还原全原生可编辑PPTX"
```

在 bash / Claude Code 中，将 `.\image2ppt.ps1` 替换为 `./image2ppt.sh` 即可（参数一致）。

## Skill 与评测规范

- Codex 技能维护源：`skills/image2ppt/`（使用 `python exports/sync_codex_skill.py` 与 `--check` 同步至 `.agents/skills/image2ppt/`）；OpenCode 运行时技能：`skills/image2ppt-runtime/SKILL.md`；Claude Code 独立维护源：`skills/image2ppt-claude/`（禁止与 Codex 版互相覆盖或派生）。
- 视觉完整性（`SSIM`、`MAE`、`ΔE2000 p95`）与原生可编辑完成度 / 拆解质检门禁 / 人工与 WPS 验收始终严格分开报告；自动化 `PASS` 不等同于人工或 WPS 最终验收。
