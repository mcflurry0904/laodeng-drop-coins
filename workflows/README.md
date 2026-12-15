# ComfyUI API Workflow 契约目录

本目录存放所有受 Git 强版本控制的 ComfyUI API 格式工作流 JSON 文件（由 ComfyUI `Save (API Format)` 导出）。

## 命名约定
- `wf_face_sculpt.json`：M4-A 指令级捏脸与局部微缺陷注入工作流
- `wf_ortho_fission.json`：M4-A 平光纯底多角换装裂变工作流
- `wf_mirror_outfit.json`：M4-B 静态对镜换装（前景隔离 + 镜面背影重绘 + 光学融合）工作流
- `wf_closeup_firstframe.json`：M4-B 肩部以上怼脸首帧生成工作流
- `wf_wan22_i2v.json`：M4-B Wan 2.2 双专家（High/Low-Noise）图生视频工作流

## 血缘追踪纪律
- 任何修改必须提交 Git，M3 配方单与 M5 出厂铭牌会自动记录当前仓库的 `workflow_git_commit`。
- 工作流内严禁写死绝对路径；动态参数（Prompt、Seed、LoRA 名称、Mask 文件名）统一通过 `src/ldc/shared/comfy_client.py` 按节点标题或占位符注入。

## Colab ComfyUI 自定义节点与权重依赖（M4-A）
- `wf_ortho_fission.json` 依赖自定义节点 `ComfyUI_PuLID_Flux_ll`（`https://github.com/lldacing/ComfyUI_PuLID_Flux_ll`）及其依赖 `facexlib`、`timm`、`eva-clip`。
- 底模/组件默认从 `$LDC_DATA_ROOT/00_models_cache/` 挂载或软链读取：`flux1-dev.safetensors`、`t5xxl_fp8_e4m3fn.safetensors`、`clip_l.safetensors`、`ae.safetensors`、`pulid_flux_v0.9.1.safetensors`。
