# 开发任务提示词：M2 清洗与特征打标（`m2_cleaner`）

> 独立开发模式：不依赖 M1 或下游模块完工。本地开发使用 `tests/fixtures/mock_m1_manifest.json` 与自建极小合成测试视频；重计算环节支持在 Colab CPU/轻量 GPU 上验证。

## 1. 任务目标与背景
请先阅读 `AGENTS.md` 和 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`。
你需要完整实现 **M2 清洗与特征打标模块**（`src/ldc/modules/m2_cleaner/`）。
本模块承担双轨使命：一方面通过零成本本地过滤剔除 MCN 口播摆拍与大面积花字贴纸、拆离“1+N”视频里的实拍动态段与剪映照片幻灯片，并提炼物理自拍运镜母版；另一方面通过单次 VLM 请求输出物理成因级 JSON，同时写入 **双层特征库** 并按正交规范分仓打包 **L1 手机质感训练集** 与 **L3 动态规律训练集**。

## 2. 严格边界与禁令
- **禁止跨模块导入**：严禁 import 其它业务模块代码；输入契约固定为 `M1Manifest`，输出契约固定为 `FeaturesPool`（见 `src/ldc/shared/schemas/m2.py`）。
- **防误洗旁路机制**：如果一条高情感纯度（`video_purity >= 0.45`）视频被硬过滤拦截（如口播或 OCR 贴纸），不得直接静默丢弃，必须将其路径记入 `dataset_pack.edge_review_queue_paths` 供后续 Label Studio 防误洗复核。
- **单次 VLM 预算铁律**：调用 VLM API 前必须经由 `BudgetLedger.check_and_reserve()`，一次请求同时产出特征 JSON 与微调 `training_caption`，严禁对同一张图拆成多次重复问答。
- **正交分仓铁律**：
  - `L1 手机质感仓`：每个源博主（`source_sec_uid`）最多写入 `5` 张图（防止过拟合特定真人脸）。
  - `L3 动态仓`：仅收录肩部以上特写、全程零手部关键点闯入的安全实拍切片，统一转码规格 `720x1280 @ 16fps`。
  - 严禁创建或写入任何包含真实博主面孔的 L2 身份训练集。

## 3. 需要实现的文件清单
在 `src/ldc/modules/m2_cleaner/` 下实现：
1. `audio_lip_filter.py`：音画双校验反摆拍过滤器——结合语音活动检测（FunASR VAD，可选轻量化降级实现以便本地无重模型单测）与 MediaPipe FaceMesh 嘴唇开合纵横比（MAR）区分“真人口播”与“纯带歌词 BGM”，叠加 OCR 大面积花字贴纸面积占比拦截。
2. `shot_splitter.py`：1+N 动静拆离与安全提纯——封装镜头切分（TransNetV2 接口 + OpenCV 场景差分轻量回退模式用于 unit 测试）与稀疏光流 RANSAC 单应性矩阵拟合：
   - 全局刚性推拉/缩放短镜（0.4~1.5s）判为静态幻灯片，用拉普拉斯方差挑最清晰帧并过 pHash 去重；
   - 存在五官非刚性运动（3~10s）判为实拍动态段，用 MediaPipe Hands 过滤掉手部闯入片段，提取头部 6DoF 姿态变化并聚类出 3～5 套 `CameraMotionTemplate`。
3. `vlm_tagger.py`：单次 VLM 结构化打标器，严格输出匹配 `CleanedFeatureItem` 所需的 `optical_defects`、`environment_clutter`、`styling_and_pose`、`dynamic_timeline`、`training_caption` 与 `risk_flags`；`--mode unit` 支持确定性 Mock 响应。
4. `dataset_packer.py`：执行 L1 单博主配额上限校验、L3 规范转码与目录打包，产出 `DatasetPackManifest`，并调用 `ldc.shared.contact_sheet.render_contact_sheet` 生成可视化抽帧验收网格图 `contact_sheet.jpg`。
5. `pipeline.py`、`cli.py`（注册至 `ldc run m2`）及可选 `service.py`（FastAPI 单条视频在线试跑接口，注册至 `ldc serve m2-api`）。

## 4. 独立单测与 Colab 验证红线（Definition of Done）
在 `tests/unit/test_m2_cleaner.py` 中覆盖并通过：
1. **音画防误杀测试**：模拟“有 BGM 语音但嘴唇 MAR 静止”与“有语音且嘴唇高频开合”两组输入，验证前者放行、后者拦截并进入高纯度防误洗队列。
2. **动静拆离测试**：用 OpenCV 合成 1 段“全局平移缩放图（模拟剪映 Ken Burns）”与 1 段“局部非刚性变化”，验证 RANSAC 分类与清晰帧抽帧逻辑正确。
3. **L1 配额硬限制测试**：向打包器喂入同一 `source_sec_uid` 的 10 张图，验证最终 L1 分仓内该博主产出 strictly `<= 5` 张。
4. **全链路 Unit 运行**：`ldc run m2 --input tests/fixtures/mock_m1_manifest.json --mode unit` 成功落盘 `02_m2_features/features_pool.json`、`contact_sheet.jpg` 和 `_DONE.json`，且通过 `FeaturesPool.model_validate_json` 校验。

提交前务必执行：
~~~bash
ruff check src/ldc/modules/m2_cleaner tests/unit/test_m2_cleaner.py
pytest tests/unit/test_m2_cleaner.py -v
~~~
