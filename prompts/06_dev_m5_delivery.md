# 开发任务提示词：M5 质检、FFmpeg 做旧与“磨坊”交付（`m5_delivery`）

> 独立开发模式：纯本地可独立开发和验收（仅依赖 FFmpeg 与 `tests/fixtures/mock_m4b_candidates.json`、`mock_recipe.json` 及本地合成测试图/视频），不依赖 M1~M4 完工。

## 1. 任务目标与背景
请先阅读 `AGENTS.md` 和 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`。
你需要实现 **M5 质检、手机画质做旧、Label Studio 磨坊收口与物理隔离交付模块**（`src/ldc/modules/m5_delivery/`）。
本模块是工厂的最后一道防线：
1. 先过零成本本地光学门禁（镜面区域人脸误检熔断 `> 0.25`）与 VLM 废片初筛；
2. 对通过初筛的 1 段怼脸动态 + N 张对镜照片执行 **FFmpeg 物理降质做旧与踩点拼接**，输出带真实手机前摄压码质感的 `final_1plusN.mp4`；
3. 提供 Label Studio 统一“磨坊”推送器（自动按比例混入真人种子与明显废片作 **暗桩**）与 FastAPI Webhook 服务（实时核算兼职暗桩命中率，低于阈值整批作废拒绝入库）；
4. 绑定不可篡改的 **出厂铭牌 `lineage.json`**，打包为物理隔离交付包。

## 2. 严格边界与禁令
- **合规铁律（绝对红线）**：
  - 严禁在 FFmpeg 命令中写入任何“篡改、伪造或刻意破坏合法 AI 合规标识”的恶意逻辑；`LineagePlate.ai_disclosure_required` 永远锁定为 `True`，交付包清单必须附带明确提醒：`请在独立真机发布页主动勾选『内容由AI生成』合规声明`。
  - 严禁包含任何自动化操控抖音 App、模拟登录或自动发视频的代码。
- **预算熔断**：VLM 质检前必须调用 `BudgetLedger.check_and_reserve()`。
- **暗桩风控铁律**：Webhook 接收到标注批次后，必须计算该批次暗桩命中率；若 `batch_honeypot_accuracy < 0.85`（读取 `configs/base.yaml`），强制标记 `batch_valid = False`，绝不将其混入有效偏好数据或触发放行交付。

## 3. 需要实现的文件清单
在 `src/ldc/modules/m5_delivery/` 下实现：
1. `qc_gate.py`：
   - 镜面人脸误检硬熔断器：在静态图/动态抽帧的 `mirror_mask` 区域内执行人脸检测（提供轻量 OpenCV Haar/InsightFace 可插拔后端），置信度 `> 0.25` 直接熔断（`mirror_fuse_triggered=True, passed=False`）。
   - VLM 废片初筛器：批量检测眼神空洞、手指/镜面穿帮、过度精修网图感与合规红线（`--mode unit` 支持确定性 Mock 评分）。
2. `ffmpeg_degrade.py`：
   - 构建可复现的 FFmpeg 滤镜链：压低轻微动态范围、叠加可控暗光颗粒噪点（`noise`）、轻度美颜柔化与手机前摄常见分辨率/帧率/低码率（`crf=26`）重编码；
   - 将 1 段怼脸动态 + N 张静态照（按每张 0.6~0.9s 踩点时长或可选 BGM 节拍）无缝拼接为 `final_1plusN.mp4`（支持 `ffmpeg` 可执行文件探测与清晰报错）。
3. `label_studio.py`：Label Studio Python SDK 封装，支持将多项目任务（M1 野生种子、M2 防误洗、M3 策略清单、M4 活人感盲测）推送至对应项目，并按 `honeypot_ratio` 自动混入暗桩并隐藏上游配方元数据。
4. `service.py`：FastAPI Webhook 服务（注册至 `ldc serve m5-webhook`），暴露 `GET /health`、`POST /webhooks/label-studio`（校验 `LDC_WEBHOOK_SECRET`、核算暗桩准确率、追加写入 `99_ledger/hitl_eval_logs.jsonl`）与 `POST /lineage/{delivery_id}/bind-douyin`（发布后手工回填 `douyin_video_id` 完成数据闭环）。
5. `pipeline.py` 与 `cli.py`：整合 QC → FFmpeg 1+N 合成 → 铭牌落盘 → `DeliveryPackageManifest` 与 `_DONE.json` 落盘，注册至 `ldc run m5`。

## 4. 独立单测与验收红线（Definition of Done）
在 `tests/unit/test_m5_delivery.py` 中覆盖并通过：
1. **镜面人脸熔断测试**：模拟镜面区域人脸置信度 `0.60` 与 `0.10`，验证前者强制熔断、后者放行。
2. **暗桩作弊拦截测试**：通过 FastAPI `TestClient` 向 `/webhooks/label-studio` 推送暗桩命中率 `0.50`（不达标）和 `1.00`（达标）两批回调，验证前者 `batch_valid=False` 拦截，后者正常记录 `hitl_eval_logs.jsonl`。
3. **FFmpeg 1+N 合成测试**：用 Pillow 生成 3 张测试图 + OpenCV/FFmpeg 生成 1 段 2 秒测试视频，实际调用 `ffmpeg_degrade.py`（若本机已安装 ffmpeg）产出真实可播放的 `final_1plusN.mp4`（无 ffmpeg 环境则测试命令构建参数并标记 skip 实跑）。
4. **铭牌与交付清单测试**：运行 `ldc run m5 --mode unit`，验证产出 `06_m5_delivery/rcp_smoke_001/lineage.json` 和 `delivery_manifest.json`，100% 通过 `LineagePlate` 与 `DeliveryPackageManifest` 校验，且 `ai_disclosure_required is True`。

提交前务必执行：
~~~bash
ruff check src/ldc/modules/m5_delivery tests/unit/test_m5_delivery.py
pytest tests/unit/test_m5_delivery.py -v
~~~
