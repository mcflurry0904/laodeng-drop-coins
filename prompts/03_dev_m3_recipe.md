# 开发任务提示词：M3 极简 1+N 配方机与异步受众反推（`m3_recipe`）

> 独立开发模式：纯本地开发与测试（零 GPU）。直接消费 `tests/fixtures/mock_features_pool.json`、`mock_blogger_asset.json`、`mock_room_asset.json` 和 `mock_m1_manifest.json`，无需等待上游完工。

## 1. 任务目标与背景
请先阅读 `AGENTS.md` 和 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`。
你需要实现 **M3 配方引擎与异步受众反推模块**（`src/ldc/modules/m3_recipe/`）。
本模块严格拒绝重型多 Agent 编排框架，由两条解耦管线组成：
- **同步主链路（确定性 1+N 配方机）**：锁定单个硅基博主身份资产与固定卧室实景，基于特征池执行 80/20 加权抽样与 7 天防重冷却，经过硬黑名单拦截后，仅调一次轻量 LLM 做提示词自然润滑，绑定当前仓库 Git Commit Hash，产出确定性的 `ProductionRecipe`（1 段无手部怼脸动态 + N 张对镜换装/连拍静态槽位）。
- **离线异步分支（慢周期受众反推）**：使用独立预算子限额（总预算 10%～15%），汇聚种子评论、M1 下游跨垂类痕迹及自家视频评论日志，MVP 阶段只聚焦产出二元增量报告 `AudienceInsightReport`：**清单 A（最炸真实情绪的正向特征组合）** 与 **清单 B（最易触发喊假/网图感的负向黑名单）**。

## 2. 严格边界与禁令
- **严禁引入 LangGraph / AutoGen / CrewAI 等重型多 Agent 框架**。
- **黑名单硬拦截（不可绕过）**：读取 `configs/blacklists.yaml` 中的三组黑名单（`anti_polish_words` 反精致词、`dynamic_forbidden_actions` 动态手部/高危动作词、`compliance_forbidden_terms` 合规红线词）。在最终落盘 `ProductionRecipe` 前必须执行正则/关键词二次扫描，一旦命中反精致词或禁止动作必须自动净化或拒绝生成，命中合规红线词直接报错中断。
- **动态安全区硬锁**：`dynamic_slot.zero_hand_enforced` 永远为 `True`，负向提示词必须强制包含防手部、防棚拍精致感约束。
- **7 天防重冷却**：持久化读写 `03_m3_recipes/cooldown_state.json`，7 天内已选过的 `feature_id` 不得重复入选（若候选池耗尽则按最久未使用降级并记录告警）。
- **血缘版本强绑定**：自动执行 `git rev-parse --short HEAD`（无 git 环境则回退 `"nogit"`）写入 `workflow_git_commit`。

## 3. 需要实现的文件清单
在 `src/ldc/modules/m3_recipe/` 下实现：
1. `sampler.py`：80/20 探索利用加权抽样器、7 天冷却状态读写器、`configs/blacklists.yaml` 与 `configs/genres/*.yaml` 加载与硬拦截校验器。
2. `prompt_polisher.py`：单次轻量 LLM 提示词润滑封装（接 `BudgetLedger`）；`--mode unit` 时使用确定性模板拼接（零外部 API 调用）。
3. `audience_async.py`：离线异步受众反推逻辑（独立预算校验），输出 `AudienceInsightReport` 落盘至 `03_m3_recipes/audience_reports/`，支持读取人工审批后的报告增量更新黑名单/特征权重。
4. `pipeline.py`：核心业务逻辑，返回 `ProductionRecipe` 与 `AudienceInsightReport`。
5. `cli.py`：注册至 `ldc run m3`（生成配方）与 `ldc run m3-async`（运行异步受众反推）。
6. `service.py`：轻量 FastAPI 服务（`GET /health`、`POST /recipes/generate`），复用 `pipeline.py`，注册至 `ldc serve m3-api`。

## 4. 独立单测与验收红线（Definition of Done）
在 `tests/unit/test_m3_recipe.py` 中覆盖并通过：
1. **黑名单硬拦截测试**：故意在 Mock 特征或 LLM 返回中塞入 `"电影感"`、`"8K"`、`"撩头发"`，验证最终 `ProductionRecipe` 中绝不残留被禁词；塞入合规违禁词时触发硬异常。
2. **7 天冷却防重测试**：连续生成 2 次配方，验证首次选中的 `feature_id` 在 7 天冷却期内不会在第二次被重复选中。
3. **80/20 与 Schema 校验测试**：使用 `tests/fixtures/` 中的全部 Mock 契约运行 `ldc run m3 --mode unit`，输出配方 100% 通过 `ProductionRecipe.model_validate_json` 校验，且正确落盘 `_DONE.json`。
4. **FastAPI 服务单测**：使用 `fastapi.testclient.TestClient` 测试 `/health` 与 `/recipes/generate` 返回 200 及合法 JSON。

提交前务必执行：
~~~bash
ruff check src/ldc/modules/m3_recipe tests/unit/test_m3_recipe.py
pytest tests/unit/test_m3_recipe.py -v
~~~
