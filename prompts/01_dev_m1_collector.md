# 开发任务提示词：M1 采集与纯度漏斗（`m1_collector`）

> 独立开发模式：本模块零 GPU 需求，不依赖 M2~M5 任何代码，可纯本地独立开发与验收。

## 1. 任务目标与背景
请先阅读仓库根目录的 `AGENTS.md` 和 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`。
你需要完整实现 **M1 采集与纯度漏斗模块**（`src/ldc/modules/m1_collector/`）。
本模块的职责不是抓泛流量大爆款，而是围绕“精神小妹儿”与“精致小女生”种子博主，在严格预算控制下筛选出 **评论区情感投射纯度高** 的无水印原生自拍样本，并硬锁 `depth=1` 顺藤摸瓜一层评论者，双轨分流产出 **野生小号种子候选** 与 **受众跨垂类生活痕迹**。

## 2. 严格边界与禁令
- **禁止跨模块导入**：严禁 import `m2_cleaner` ~ `m5_delivery` 任何代码。
- **只认契约与存储抽象**：所有文件读写必须通过 `ldc.shared.storage.StorageManager`，输入输出模型必须使用 `src/ldc/shared/schemas/m1.py` 和 `common.py`。
- **预算硬熔断铁律**：每次调用 TikHub API 或轻量 LLM API 前，必须先调用 `ldc.shared.budget.BudgetLedger.check_and_reserve()`；触发 `BudgetExceededError` 时优雅收尾并落盘 `_DONE.json(status="budget_halted")`，不得丢失已拉取缓存。
- **防重复扣费缓存**：对 `sec_uid`、`aweme_id`、`cid` 的原始 API 响应全部持久化到 `01_m1_raw/cache/`，命中缓存直接读取，绝不为同一数据付两次钱。
- **下游硬锁 1 层 + 隐私探针**：代码中强制断言 `downstream_depth == 1` 绝不递归；展开评论者前先调用轻量 Profile 接口校验关注/点赞公开状态，私密账号零额外调用并顺位递补下一个评论者。

## 3. 需要实现的文件清单
在 `src/ldc/modules/m1_collector/` 下按“核心与入口分离”原则实现：
1. `tikhub_client.py`：封装 TikHub HTTP 客户端（含 `tenacity` 重试、`modal_id`/链接反查真实 `sec_uid`、博主作品列表拉取、无水印下载直链获取、评论分页拉取、Profile 隐私探针、关注列表拉取），内置本地 JSON 缓存层与预算扣减钩子；`--mode unit` 时支持注入 Mock Transport 零网络运行。
2. `purity_scorer.py`：
   - 前置硬过滤：剔除时长 `> 25s`、挂购物车广告 (`has_shopping_cart=True`)、评论数 `< 15` 的作品。
   - 批量情感纯度打分：按每批 50 条评论调用轻量 LLM（Strict JSON 输出），按规则归类计分（真情实感投射 `+3`、质疑喊假 `-5`、踢除水军），计算 `video_purity` 并按配置阈值（默认 `>= 0.35`）放行；提取情感投射最强的 Top N 评论者。
   - 野生种子共现打分（轨道 A）：对公开关注列表做反大网红对数惩罚评分 `WildSeedScore = cooccurrence_count / log10(follower_count + 10)`，过滤掉大网红，输出待复核野生种子列表。
   - 跨垂类痕迹提取（轨道 B）：提取典型评论者的 IP 属地、简介与非美女垂类关注标签写入 `DownstreamTrace`。
3. `pipeline.py`：纯核心业务编排，仅接收配置与 Pydantic 对象，返回 `M1Manifest` 与运行指标（含实测 `cost_per_qualified_video_cny` 单条成本探针值）。
4. `cli.py`：Typer 子命令，并注册到 `src/ldc/main.py` 的 `ldc run m1`：
   - 参数：`--seeds-file`（支持 txt/json）、`--mode [unit|smoke|prod]`、`--run-id`、`--budget-cap`。
   - 落盘：`01_m1_raw/m1_manifest.json` 与 `01_m1_raw/_DONE.json`。

## 4. 独立单测与验收红线（Definition of Done）
必须在 `tests/unit/test_m1_collector.py` 中覆盖并通过以下全部测试：
1. **预算熔断测试**：将预算设为极小值，验证超出前立刻触发 `BudgetExceededError`，且落盘 `_DONE.json(status="budget_halted")`。
2. **缓存幂等测试**：同一 `sec_uid` / `aweme_id` 连续跑两次，验证第二次外部 API 调用次数为 `0`。
3. **纯度漏斗测试**：构造包含 `>25s`、挂车广告、低纯度视频和高纯度视频的 Mock 样本，验证仅高纯度视频触发“下载无水印原片”动作。
4. **隐私探针与 1 层硬锁测试**：构造私密评论者 + 公开评论者样本，验证私密账号不触发关注列表调用且顺位递补，输出 `M1Manifest.downstream_depth == 1`。
5. **CLI 端到端单测**：运行 `ldc run m1 --mode unit` 零外部密钥报错、零异常退出，输出 JSON 100% 通过 `M1Manifest.model_validate_json` 校验。

提交前务必执行并确保全绿：
~~~bash
ruff check src/ldc/modules/m1_collector tests/unit/test_m1_collector.py
pytest tests/unit/test_m1_collector.py -v
~~~
