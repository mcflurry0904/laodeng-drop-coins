# laodeng-drop-coins

面向抖音生态的 **硅基视频博主 AIGC 工厂 MVP** 工程骨架。
本仓库采用 **“契约先行、Drive 做总线、本地写脚本、Colab 当无头 GPU、最后跑 `--mode smoke` 穿线”** 的模块化研发范式，彻底解耦具体 CodingAgent 工具与底层云算力平台。

## 1. 快速初始化

~~~bash
# 1. 创建虚拟环境并安装本地基础依赖与测试工具
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[local,dev]"

# 2. 复制环境变量模板并填写密钥与 LDC_DATA_ROOT
cp .env.example .env

# 3. 校验全部跨模块契约 Schema 与 Mock 夹具
pytest -q

# 4. 查看统一 CLI 入口
ldc --help
~~~

## 2. 核心目录一览

- `AGENTS.md`：所有 CodingAgent（Claude Code / Cursor / Codex / Antigravity 等）进场必读的工程总纲。
- `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`：产品定位、合规底线、六大模块职责与存算分离架构对齐文档。
- `prompts/`：6 个完全独立、零前后依赖的模块开发提示词 + 1 份端到端冒烟集成提示词。
- `src/ldc/shared/`：跨模块公共地基（Pydantic v2 数据契约、Drive/OSS 存储抽象、原子预算熔断账本、验收网格预览图、ComfyUI 无头客户端）。
- `src/ldc/modules/`：六大独立业务模块槽位（`m1_collector` ~ `m5_delivery`），内部统一执行 Core (`pipeline.py`) 与 Entrypoints (`cli.py` / `service.py` / `daemon.py`) 分离。
- `runtime/`：与 Agent 解耦的算力调度适配层（`local` / `colab-cli` / `ssh`）与无状态 Colab 引导 Notebook。
- `tests/fixtures/`：六大模块的标准化 Mock 契约样本，确保每个模块在不依赖上游完工的前提下即可独立开发与单测。

## 3. 并行开发与验证流程

1. 阅读 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md` 确认边界。
2. 任选一个模块，打开 `prompts/` 下对应的提示词文件，直接投喂给任意 CodingAgent。
3. 零 GPU 模块（M1 / M3 / M5 本地部分）在本地通过 Mock 夹具与 `pytest` 验收；重算力模块（M2 / M4-A / M4-B）本地过单测后，借助 `runtime/colab/bootstrap.ipynb` 或 `runtime/adapters/` 拉起 Colab GPU 验证并自动产出 `contact_sheet.jpg` 与 `_DONE.json`。
4. 六个模块全部过线封版后，使用 `prompts/07_dev_smoke_integration.md` 完成 `ldc smoke` 端到端穿线冒烟测试。
