# 模块独立开发提示词使用说明

本目录包含 6 份 **完全相互解耦、零前后依赖** 的模块开发提示词（`01` ~ `06`），以及 1 份全部模块封版后用于端到端穿线的集成提示词（`07`）。

## 为什么可以任意顺序、并行开发？
1. 所有模块的输入输出已在 `src/ldc/shared/schemas/` 中用 Pydantic v2 锁死。
2. `tests/fixtures/` 已备齐全部上游 Mock JSON 契约，任何模块都不需要等待上游模块开发完成即可跑通 `unit` 和 `smoke` 测试。
3. 任意模块严禁 `import` 其它业务模块代码，唯一协作媒介是 `StorageManager`（`$LDC_DATA_ROOT`）与 Schema 文件。

## 推荐给 CodingAgent 的投喂方式
- **Claude Code / Cursor / Codex / Antigravity 通用**：打开新会话，让 Agent 先读根目录 `AGENTS.md` 与 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`，然后直接粘贴对应 `prompts/0X_dev_*.md` 的全文作为本轮任务指令。
- **推荐并行推进策略**：
  - 零碎时间（本地无 GPU）：并行推进 `01`（M1）、`03`（M3）、`06`（M5 本地做旧与 Webhook）。
  - 整块时间（配合 Colab L4/A100）：按风险优先级攻克 `04`（M4-A 造脸与微调）与 `05`（M4-B 1+N 无头渲染），再收口 `02`（M2 清洗与打标）。
  - 6 个模块均通过独立验收后，执行 `07`（端到端 `--mode smoke` 冒烟穿线）。
