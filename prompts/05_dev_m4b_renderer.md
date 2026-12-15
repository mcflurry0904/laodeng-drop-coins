# 开发任务提示词：M4-B 1+N 无头渲染引擎（`m4b_renderer`）

> 独立开发模式：本地使用 `tests/fixtures/mock_recipe.json`、`mock_room_asset.json`、`mock_blogger_asset.json` 和 Mock ComfyUI 服务端完成全部管线逻辑与几何算子单测；真机渲染在 Colab A100 上拉起无头 ComfyUI 验证。

## 1. 任务目标与背景
请先阅读 `AGENTS.md` 和 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`。
你需要实现 **M4-B 1+N 无头渲染模块**（`src/ldc/modules/m4b_renderer/`）。
核心理念是“工厂无头出片，严禁手动拖拉拽 ComfyUI 网页”：消费 M3 产出的 `ProductionRecipe`，绑定固定卧室实景资产（`RoomAssetSpec`）与博主资产（`BloggerAssetBundle`），先串行完成前景与镜面物理隔离的静态对镜换装与怼脸首帧批产，随后 **强制调用 `POST /free` 清空显存**，再切换 Wan 2.2 双专家模型生成 5～10 秒零手部交互怼脸动态视频。

## 2. 严格边界与禁令
- **零 Web UI 依赖**：全部渲染通过 `src/ldc/shared/comfy_client.py` 与 `workflows/*.json` API 驱动。
- **前景与镜面物理隔离（杜绝双脸穿帮）**：
  - 实现光学镜面缩放几何算子：`k = D1 / (D1 + 2 * D2)`，根据 `MirrorCalibration` 将前景人物轮廓 Mask 等比缩放、偏移并与 `mirror_mask` 取交集（扣除前景遮挡区），生成镜中背影轮廓约束 Mask。
  - 实现光学物理降级合成工具：镜面区施加轻度高斯模糊（`mirror_blur_radius_px`，默认 `1.8~3.0px`）、玻璃反射衰减（`0.85~0.90` 略偏冷绿）并叠回 `mirror_surface_map` 反光脏污层。
- **强制显存分时清理**：静态 Pass 与动态 Wan 2.2 Pass 之间 **必须** 调用 `ComfyClient.free_vram(unload_models=True, free_memory=True)`，并将结果如实记录到 `M4BCandidatesManifest.vram_cleared_between_passes`。
- **硬件自检红线**：非 `unit` 模式下若检测到 GPU 显存 `< 24GB`，拒绝拉起 Wan 2.2 I2V 渲染并明确提示切换 Colab A100/L4。
- **验收单强制生成**：所有候选图与动态首帧抽帧拼成 `05_m4_candidates/{rcp_id}/contact_sheet.jpg`，同步落盘 `candidates_manifest.json` 和 `_DONE.json`。

## 3. 需要实现的文件清单
在 `src/ldc/modules/m4b_renderer/` 下实现：
1. `daemon.py`：ComfyUI 无头后台守护进程管理器（拉起 `python main.py --listen --port 8188`、等待 `/system_stats` 就绪、优雅停止、显存查询），并注册至 `ldc serve m4b-comfy`。
2. `mirror_geometry.py`：纯 OpenCV/NumPy 光学与几何算子——计算镜中缩放比 `k`、生成镜面背影投影约束 Mask、执行镜面光学失焦与青绿玻璃衰减 + 脏污层叠加合成。
3. `static_pass.py`：读取 `ProductionRecipe.static_slots` 与 `RoomAssetSpec`，注入参数至 `workflows/wf_mirror_outfit.json` 和 `workflows/wf_closeup_firstframe.json`，串行调度前景绘制 → 镜面重绘 → 光学合成，并产出静态候选与最优 `720x1280` 怼脸首帧。
4. `dynamic_pass.py`：执行强制 `free_vram()` 后，注入首帧与 `dynamic_slot` 参数至 `workflows/wf_wan22_i2v.json`（High-Noise 专家挂 L3 动态 LoRA，Low-Noise 专家卸动态 LoRA，默认 25~30 步关闭加速 LoRA），产出动态候选。
5. `pipeline.py` 与 `cli.py`：整合静态 + 清显存 + 动态 + 网格验收单生成，注册至 `ldc run m4b`（支持 `--recipe`、`--mode [unit|smoke|prod]`、`--static-only`、`--dynamic-only`）。
6. 在 `workflows/` 下提供最小合法占位模板 JSON（`wf_mirror_outfit.json`、`wf_closeup_firstframe.json`、`wf_wan22_i2v.json`），带清晰参数占位键，便于 Colab 端直接替换为实测导出的 API JSON。

## 4. 独立单测与 Colab 验证红线（Definition of Done）
在 `tests/unit/test_m4b_renderer.py` 中覆盖并通过：
1. **光学几何算子测试**：验证 `D1=0.6, D2=0.4` 时 `k` 约等于 `0.4286`，合成测试 Mask 投影缩放后严格落于 `mirror_mask` 内且扣除前景遮挡区，镜面降级合成后亮度衰减与模糊效果可观测。
2. **显存清理顺序断言测试**：使用 Mock `ComfyClient` 记录调用序列，断言 `free_vram()` 严格发生在最后一次静态任务之后、第一次 Wan 2.2 动态任务之前。
3. **无头 Unit 端到端测试**：运行 `ldc run m4b --recipe tests/fixtures/mock_recipe.json --mode unit`，成功落盘 `candidates_manifest.json`（通过 `M4BCandidatesManifest` 校验）、`contact_sheet.jpg` 和 `_DONE.json`。

提交前务必执行：
~~~bash
ruff check src/ldc/modules/m4b_renderer tests/unit/test_m4b_renderer.py
pytest tests/unit/test_m4b_renderer.py -v
~~~
