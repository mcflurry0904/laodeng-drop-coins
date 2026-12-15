# AGENTS.md — laodeng-drop-coins 跨 Agent 工程总纲

> 本文档与具体工具无关，适用于任何 CodingAgent（Claude Code、Cursor、Codex、Antigravity 等）以及人类开发者。
> 在修改任何代码或执行任何云端任务前，必须严格遵守以下铁律。

---

## 1. 项目定位与不可突破的红线

- **核心定位**：打造面向抖音单身、低收入、有情感需求群体的 **硅基视频博主**（双线对照：`jingshen_xiaomei` 精神小妹儿 / `jingzhi_girl` 精致小女生）。追求 **“活人感、粗糙生活气息、可触达感”**，严禁做成精致棚拍感或播音员式数字人。
- **MVP 锁死形态（1+N）**：
  - **1 段动态**：5～10 秒、肩部以上怼脸特写、**无台词、零手部入镜交互**、仅包含自然微表情与固定物理运镜规律。
  - **N 张照片**：固定居家实景底景 + 固定全身镜的对镜换装 / 同日连拍照片，按鼓点做相册卡点拼接。
- **合规红线（最高优先级）**：
  1. **严禁擦除或篡改 AI 生成标识**：遵守《人工智能生成合成内容标识办法》，不得编写任何剥离/伪造平台合规 AI 隐式或显式标识的代码；发布端主动配合抖音“内容由 AI 生成”声明。
  2. **绝不做诈骗与高危擦边**：视觉冲击力来自妆造反差、神态氛围与生活感，严禁高露肤度擦边、诱导互动起号话术或虚假私信诈骗。
  3. **发布端物理隔离**：本仓库任何代码严禁模拟操控抖音 App、严禁写入自动登录/自动发视频脚本；交付物止步于 `06_m5_delivery/{rcp_id}/` 待发压缩包与出厂铭牌。

---

## 2. 研发范式与架构铁律

### 2.1 契约先行与独立开发
- 六大模块（`m1_collector`, `m2_cleaner`, `m3_recipe`, `m4a_identity`, `m4b_renderer`, `m5_delivery`）**禁止相互直接 import 彼此的内部代码**。
- 模块之间唯一允许的通信方式是通过 `src/ldc/shared/schemas/` 定义的 **Pydantic v2 JSON 契约** 与 `LDC_DATA_ROOT` 文件总线。
- 任何模块都必须能够仅依赖 `tests/fixtures/` 中的 Mock JSON 与占位媒体独立完成开发、单测与验收。

### 2.2 一核多入口（Core 与 Entrypoints 分离）
每个业务模块目录必须遵守以下分层：
- `pipeline.py`：纯业务逻辑，只接收和返回 Pydantic Schema 对象，不解析命令行参数，不直接绑定 HTTP 路由。
- `cli.py`：批处理入口，负责参数解析、读取 `LDC_DATA_ROOT` 契约、调用 `pipeline.py`、落盘验收单（`contact_sheet.jpg`）与 `_DONE.json`。
- `service.py` / `daemon.py`（按需）：
  - FastAPI 服务（如 M3 配方接口、M4-A 捏脸常驻服务、M5 Label Studio Webhook）。
  - 重型引擎守护进程（如 M4-B ComfyUI 无头进程与 `POST /free` 显存管理）。
- 统一由根目录 `ldc` CLI 暴露三个标准动词：`ldc run <task>`、`ldc serve <service>`、`ldc smoke`。

### 2.3 Agent 无关的算力调度原则
- 业务代码**绝不允许**写死 Colab 路径（如硬编码 `/content/drive/...`）或耦合特定 Agent 的私有 MCP 协议。
- 所有路径读写必须统一经由 `ldc.shared.storage.StorageManager`（底层读取环境变量 `LDC_DATA_ROOT`）。
- 本地只写纯 Python CLI/Service 代码，绝不在 `.ipynb` Notebook 里堆积核心业务逻辑；`runtime/colab/bootstrap.ipynb` 仅作为无状态引导器（挂 Drive → 拉仓/装模块依赖 → 调 `ldc` 命令 → 写 `_DONE.json`）。

### 2.4 硬件与成本熔断红线
- **硬件匹配红线**：
  - 严禁在 Colab 免费 T4（12G 系统内存 / 15G 显存）上尝试硬加载 58G 级大模型或 Wan 2.2 全量权重导致 OOM 死循环。
  - M4-A（造脸/LoRA 训练）与 M4-B（对镜渲染 + Wan 2.2 I2V）必须声明最低硬件要求为 **Colab L4 (24G) / A100 (40G/80G)**；静态切动态阶段必须强制调用 ComfyUI `POST /free` 清理显存。
- **预算硬熔断红线**：
  - 所有外部付费 API 调用（TikHub、LLM、VLM）前必须调用 `ldc.shared.budget.BudgetLedger.check_and_reserve()`，触及配额上限立即抛出 `BudgetExceededError` 优雅熔断，绝不静默超支。
  - M1 采集必须对 `sec_uid` / `aweme_id` / `cid` 落本地 JSON 缓存，杜绝调试重跑重复扣费；下游扩散代码层硬锁 `depth == 1`。

---

## 3. 外部资产总线目录契约（`LDC_DATA_ROOT`）

Git 仓库严禁提交任何视频、模型权重或大体积图像。所有数据资产严格按以下相对路径存放在 `$LDC_DATA_ROOT`（MVP 阶段为 Google Drive，生产阶段平滑切阿里云 OSS / S3）：

~~~text
$LDC_DATA_ROOT/
├── 00_models_cache/                 # 只读底模、VAE、CLIP、InsightFace 缓存
├── 01_m1_raw/                       # M1 产出: cache/, raw_videos/, comments/, seed_frames/, m1_manifest.json
├── 02_m2_features/                  # M2 产出: features_pool.json, datasets/{l1_style, l3_motion}/
├── 03_m3_recipes/                   # M3 产出: recipes/rcp_*.json, cooldown_state.json, audience_reports/
├── 04_assets_locked/                # 封版数字资产 (跨视频强锁定)
│   ├── bloggers/{blogger_id}/       # Master_Face.png, l2_identity_v1.safetensors, body_betas.npy, asset.json
│   └── rooms/{room_id}/             # clean_plates/, masks/, mirror_surface.png, room.json
├── 05_m4_candidates/{rcp_id}/       # M4-B 产出: mirror_imgs/, closeup_videos/, contact_sheet.jpg, _DONE.json
├── 06_m5_delivery/{rcp_id}/         # M5 产出: final_1plusN.mp4, lineage.json, delivery_manifest.json
└── 99_ledger/                       # budget_ledger.json, hitl_eval_logs.jsonl
~~~

---

## 4. 代码风格与验收命令

- Python >= 3.10，强制类型注解，核心数据模型一律继承 `pydantic.BaseModel`（Pydantic v2）。
- 每个模块必须支持 `--mode [unit|smoke|prod]` 三档运行模式：
  - `unit`：使用极小 Mock 输入，零 GPU / 零外部收费 API 即可跑通完整逻辑链路。
  - `smoke`：缩量全流程（小样本真实逻辑，产出 `_DONE.json` 与 `contact_sheet.jpg`）。
  - `prod`：按 `configs/base.yaml` 生产抽卡量运行。
- 提交前必须执行并通过以下命令：

~~~bash
ruff check src tests runtime
pytest -q
~~~
