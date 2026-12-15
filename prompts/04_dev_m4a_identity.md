# 开发任务提示词：M4-A 造脸、防撞脸与分层微调（`m4a_identity`）

> 独立开发模式：本地完成逻辑、防撞脸校验与训练配置生成单测；实际推理捏脸、多角裂变与 LoRA 训练在 Colab L4/A100 上执行验证。不依赖 M1~M3 完工。

## 1. 任务目标与背景
请先阅读 `AGENTS.md` 和 `docs/MVP_ALIGNMENT_AND_ARCHITECTURE.md`。
你需要实现 **M4-A 零侵权造脸与核心数字资产冷启动模块**（`src/ldc/modules/m4a_identity/`）。
本模块负责低频建库：为每位硅基博主打造完全原创的 `Master_Face`（确保数学上不撞脸任何真实种子）、绑定现实娇小体型向量（`body_betas.npy`，消灭九头身超模味）、按“平光、纯底、杂衣、多角”铁律裂变并提纯干净训练集，并封装 L1（质感）/ L2（身份）/ L3（动态）分层 LoRA 的标准化训练入口与正交压测门禁。

## 2. 严格边界与禁令
- **硬件硬红线**：在真实训练或重型推理启动前必须做显存自检，若检测到显存 `< 20GB`（如 Colab 12G 内存 / 15G T4），直接拒绝执行重型训练并给出明确报错提示“请切换 Colab L4/A100”，严禁硬扛 OOM。
- **防撞脸红线（`< 0.35`）**：使用 InsightFace (`buffalo_l`) 计算候选原创脸与种子参考帧库全部人脸的余弦相似度；只要 `max_cosine_similarity >= 0.35`，`AntiCollisionRecord.passed` 必须为 `False` 且禁止进入封版阶段。
- **正交裂变提纯红线（`0.65 ~ 0.85`）**：过低说明人物漂移，过高说明机械复制缺乏角度/表情多样性；自动过滤掉区间外的图片，目标提纯至 35～45 张并自动生成剥离式 Caption（只描述衣服、光线、角度，剥离面部固有特征词）。
- **三光源跨场景压测红线（`> 0.62`）**：L2 身份 LoRA 产出后需对多光源测试图做两两互检，低于 `0.62` 禁止封版。
- **强制可视化验收单**：每次捏脸批产、裂变提纯、压测结束后，必须调用 `ldc.shared.contact_sheet.render_contact_sheet` 生成带相似度分数的 `contact_sheet.jpg` 和 `_DONE.json`。

## 3. 需要实现的文件清单
在 `src/ldc/modules/m4a_identity/` 下实现：
1. `anti_collision.py`：InsightFace `buffalo_l` 特征提取与批量余弦相似度比对器（`--mode unit` 支持注入确定性 Mock Embedding Provider 以便零 GPU 单测），输出 `AntiCollisionRecord` 与 `OrthoEvalResult`。
2. `face_sculpt.py`：多特征潜空间融合 / 指令级局部微缺陷注入封装（对接 `ComfyClient` 与 `workflows/wf_face_sculpt.json`），支持流派配置（`jingshen_xiaomei` / `jingzhi_girl`）与 `body_betas.npy` 10 维 SMPL-X 娇小体型默认参数生成。
3. `ortho_fission.py`：“平光、纯底、杂衣、多角”多角度裂变任务编排 + `0.65 ~ 0.85` 黄金区间过滤 + 剥离式 `.txt` Caption 生成器。
4. `lora_trainer.py`：按层（`l1_style` / `l2_identity` / `l3_motion`）动态生成 `ai-toolkit`（图像 L1/L2）或 `musubi-tuner`（视频 L3）标准 YAML 训练配置并执行子进程封装（含显存门禁校验与产出 `LoraArtifact`）。
5. `pipeline.py`：整合造脸校验、裂变提纯、训练封装与封版写入 `04_assets_locked/bloggers/{blogger_id}/asset.json`（契约：`BloggerAssetBundle`）。
6. `cli.py`：注册至 `ldc run m4a`（支持子动作 `--step [sculpt|anti-collision|fission|train|verify-locked]`）。
7. `service.py`：可选常驻 FastAPI 捏脸微调推理服务（注册至 `ldc serve m4a-sculpt`），方便在 Colab A100/L4 上热驻留模型连续挑脸不反复重载底模。

## 4. 独立单测与 Colab 验证红线（Definition of Done）
在 `tests/unit/test_m4a_identity.py` 中覆盖并通过：
1. **防撞脸硬红线测试**：构造相似度 `0.42`（拦截）与 `0.26`（放行）两组 Mock 向量，验证 `AntiCollisionRecord.passed` 严格按 `< 0.35` 判定。
2. **裂变黄金区间测试**：喂入相似度分布在 `0.50`、`0.72`、`0.93` 的候选样本，验证仅 `0.65 ~ 0.85` 区间样本留存并生成正确剥离式 Caption。
3. **训练配置生成与显存红线测试**：验证 `l1_style` / `l2_identity` / `l3_motion` 生成合法配置，且当模拟显存 `< 20GB` 时在非 unit 模式下拒绝启动。
4. **验收单与资产契约测试**：运行 `ldc run m4a --step verify-locked --mode unit` 或完整 unit 流程，验证生成 `contact_sheet.jpg`、`_DONE.json` 及合法的 `BloggerAssetBundle` JSON。

提交前务必执行：
~~~bash
ruff check src/ldc/modules/m4a_identity tests/unit/test_m4a_identity.py
pytest tests/unit/test_m4a_identity.py -v
~~~
