# 集成任务提示词：端到端 `--mode smoke` 冒烟穿线（`smoke_runner`）

> 执行前提：仅在 M1 ~ M5 六大模块各自完成独立开发并通过单元测试后执行本任务。

## 1. 任务目标与背景
请先阅读 `AGENTS.md`、`docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md` 与 `configs/smoke.yaml`。
你需要完善 `src/ldc/pipelines/smoke_runner.py` 与 `src/ldc/main.py` 中的 `ldc smoke` 命令，实现 **“缩量不缩流程”** 的端到端冒烟总控编排器，将已封版的 M1 → M2 → M3 → M4-A（资产校验）→ M4-B → M5 串成一条 **零手工改路径、零手工搬文件、零手动填参数** 的自动化验证链路。

## 2. 核心编排逻辑
按顺序调度以下 6 个阶段，每阶段结束校验对应的 `_DONE.json`：
1. **Stage 1（Local）**：执行 `ldc run m1 --mode smoke`（优先命中缓存，放行 2 位种子），校验 `01_m1_raw/m1_manifest.json`。
2. **Stage 2（Local / Colab CPU）**：执行 `ldc run m2 --mode smoke`（处理 `<= 5` 条视频），校验 `02_m2_features/features_pool.json`。
3. **Stage 3（Local）**：执行 `ldc run m3 --mode smoke`，产出真实 `03_m3_recipes/recipes/rcp_smoke_001.json`。
4. **Stage 4（Local）**：执行 `ldc run m4a --step verify-locked --mode smoke`（冒烟跳过耗时重训，仅严格校验封版 `Master_Face`、`body_betas.npy` 与 L1/L2/L3 LoRA 路径与防撞脸记录完整有效）。
5. **Stage 5（GPU Adapter：`--gpu-target [local|colab|ssh]`）**：通过 `runtime/adapters/` 调度 `ldc run m4b --mode smoke`（缩量生成 3 张对镜照 + 1 条 5 秒 Wan 2.2 动态），若目标为 `colab` 交互模式则输出一键 Colab 启动指令并支持 `--resume-from m5` 断点续跑。
6. **Stage 6（Local）**：执行 `ldc run m5 --mode smoke`，自动完成光学门禁、VLM 初筛、FFmpeg 1+N 做旧合成与出厂铭牌落盘，输出 `06_m5_delivery/rcp_smoke_001/final_1plusN.mp4` 和 `lineage.json`。

## 3. 端到端验收红线（Definition of Done）
在 `tests/integration/test_smoke_e2e.py` 中实现并通过：
1. **全链路 Unit 级干跑冒烟**：在临时 `LDC_DATA_ROOT` 下执行 `ldc smoke --config configs/smoke.yaml --gpu-target local --dry-unit`，6 个阶段零手工干预全部绿灯。
2. **血缘追溯闭环断言**：读取最终落盘的 `lineage.json`，验证其 `recipe_id`、`blogger_id`、`room_id`、`workflow_git_commit`、`l1/l2/l3_lora_version` 与上游 M3 配方单、M4-B 候选清单 100% 字节级一致。
3. **断点续跑验证**：验证 `--resume-from m4b` 或 `--resume-from m5` 可跳过已存在 `_DONE.json(status="success")` 的上游阶段。
4. **全局预算账本审计**：冒烟完成后读取 `99_ledger/budget_ledger.json`，打印分模块开销汇总表。

提交前务必执行：
~~~bash
ruff check src tests runtime
pytest -q
~~~
