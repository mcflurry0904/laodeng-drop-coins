#!/usr/bin/env bash
# Stateless Colab entrypoint: installs deps, provisions ComfyUI + cached weights,
# patches PuLID for ComfyUI 0.49.0, verifies nodes on 127.0.0.1:8188, and runs `ldc`.
set -euo pipefail

EXTRA=""
BENCH_MODELS=0
SKIP_SPACE_CHECK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --extra)
      EXTRA="$2"
      shift 2
      ;;
    --bench-models)
      BENCH_MODELS=1
      shift
      ;;
    --skip-space-check)
      SKIP_SPACE_CHECK=1
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ -z "${LDC_DATA_ROOT:-}" ]]; then
  export LDC_DATA_ROOT="/content/drive/MyDrive/laodeng_drop_coins"
fi
export COMFYUI_DIR="${COMFYUI_DIR:-/content/ComfyUI}"

echo "[LDC Colab Entrypoint] LDC_DATA_ROOT=${LDC_DATA_ROOT}"
echo "[LDC Colab Entrypoint] COMFYUI_DIR=${COMFYUI_DIR}"

HAS_GPU=0
if command -v nvidia-smi >/dev/null 2>&1; then
  HAS_GPU=1
  echo "[LDC Colab Entrypoint] GPU detected:"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
  echo "[LDC Colab Entrypoint] Running in CPU-only mode."
fi

if [[ -n "$EXTRA" ]]; then
  echo "[LDC Colab Entrypoint] Installing package with extra: [${EXTRA}]"
  pip install -q -e ".[${EXTRA}]"
else
  pip install -q -e "."
fi

check_disk_space() {
  local target_dir="$1"
  local min_gb="$2"
  mkdir -p "${target_dir}"
  if [[ "${SKIP_SPACE_CHECK}" -eq 1 ]]; then
    echo "[LDC Disk] Skipping disk space check (--skip-space-check)."
    return 0
  fi
  local avail_gb
  avail_gb=$(df -BG --output=avail "${target_dir}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo "")
  if [[ -n "${avail_gb}" && "${avail_gb}" -lt "${min_gb}" ]]; then
    echo "[LDC Disk] WARNING: Available space at ${target_dir} is ${avail_gb}GB (< ${min_gb}GB required)." >&2
    echo "[LDC Disk] Free up space or re-run with --skip-space-check to continue anyway." >&2
    return 1
  fi
  echo "[LDC Disk] Available space at ${target_dir}: ${avail_gb:-unknown}GB (threshold: ${min_gb}GB)"
}

download_if_missing() {
  local dest="$1"
  local primary_url="$2"
  local fallback_url="${3:-}"

  if [[ -s "${dest}" ]]; then
    echo "[LDC Cache] Hit: ${dest}"
    return 0
  fi

  mkdir -p "$(dirname "${dest}")"
  local part="${dest}.part"
  local -a auth_args=()
  if [[ -n "${HF_TOKEN:-}" && "${primary_url}" == *"huggingface.co"* ]]; then
    auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
  fi

  echo "[LDC Cache] Downloading -> ${dest}"
  if curl -fL --retry 3 --retry-delay 3 -C - "${auth_args[@]}" -o "${part}" "${primary_url}"; then
    mv -f "${part}" "${dest}"
    return 0
  fi

  if [[ -n "${fallback_url}" ]]; then
    echo "[LDC Cache] Primary failed, trying fallback -> ${fallback_url}"
    rm -f "${part}"
    local -a fb_auth_args=()
    if [[ -n "${HF_TOKEN:-}" && "${fallback_url}" == *"huggingface.co"* ]]; then
      fb_auth_args=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi
    if curl -fL --retry 3 --retry-delay 3 -C - "${fb_auth_args[@]}" -o "${part}" "${fallback_url}"; then
      mv -f "${part}" "${dest}"
      return 0
    fi
  fi

  rm -f "${part}"
  echo "[LDC Cache] ERROR: Failed to download ${dest}" >&2
  return 1
}

patch_pulid_for_comfy_049() {
  local pulid_dir="$1"
  python3 - "${pulid_dir}" <<'PY'
import pathlib
import py_compile
import sys

root = pathlib.Path(sys.argv[1])
patched_any = False

for py_file in sorted(root.rglob("*.py")):
    src = py_file.read_text(encoding="utf-8")
    idx = src.find("def pulid_forward_orig(")
    if idx == -1:
        continue

    paren_start = src.find("(", idx)
    depth = 0
    pos = paren_start
    while pos < len(src):
        ch = src[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        pos += 1

    if pos >= len(src):
        raise RuntimeError(f"Unclosed pulid_forward_orig signature in {py_file}")

    sig_inner = src[paren_start + 1 : pos]
    if "**kwargs" not in sig_inner:
        stripped = sig_inner.rstrip()
        sep = "" if (not stripped or stripped.endswith(",")) else ", "
        new_sig = f"{stripped}{sep}**kwargs"
        src = src[: paren_start + 1] + new_sig + src[pos:]
        py_file.write_text(src, encoding="utf-8")
        patched_any = True
        print(f"[LDC Patch] Injected **kwargs into pulid_forward_orig in {py_file}")
    else:
        print(f"[LDC Patch] pulid_forward_orig already has **kwargs in {py_file}")

    py_compile.compile(str(py_file), doraise=True)

if not patched_any:
    print("[LDC Patch] No unpatched pulid_forward_orig found.")
PY
}

setup_comfyui_and_models() {
  # 1. Idempotent ComfyUI installation
  if [[ ! -d "${COMFYUI_DIR}" ]]; then
    echo "[LDC ComfyUI] Cloning ComfyUI into ${COMFYUI_DIR}"
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFYUI_DIR}"
  fi
  if [[ -n "${COMFYUI_COMMIT:-}" ]]; then
    echo "[LDC ComfyUI] Checking out COMFYUI_COMMIT=${COMFYUI_COMMIT}"
    git -C "${COMFYUI_DIR}" fetch --depth 1 origin "${COMFYUI_COMMIT}" || true
    git -C "${COMFYUI_DIR}" checkout -q "${COMFYUI_COMMIT}"
  fi
  echo "[LDC ComfyUI] Commit: $(git -C "${COMFYUI_DIR}" rev-parse HEAD 2>/dev/null || echo 'unknown')"

  if [[ -f "${COMFYUI_DIR}/requirements.txt" ]]; then
    echo "[LDC ComfyUI] Installing ComfyUI requirements (preserving CUDA torch)"
    local filtered_req="/tmp/comfy_reqs_filtered.txt"
    grep -viE '^(torch|torchvision|torchaudio)([<>=!~ ]|$)' "${COMFYUI_DIR}/requirements.txt" > "${filtered_req}" || true
    pip install -q -r "${filtered_req}"
  fi

  if [[ "${HAS_GPU}" -eq 1 ]]; then
    pip install -q onnxruntime-gpu
  fi
  pip install -q "ml_dtypes>=0.5.0"

  # 2. Custom node: ComfyUI_PuLID_Flux_ll
  local pulid_dir="${COMFYUI_DIR}/custom_nodes/ComfyUI_PuLID_Flux_ll"
  if [[ ! -d "${pulid_dir}" ]]; then
    echo "[LDC ComfyUI] Installing ComfyUI_PuLID_Flux_ll into ${pulid_dir}"
    git clone --depth 1 https://github.com/lldacing/ComfyUI_PuLID_Flux_ll "${pulid_dir}"
  fi
  if [[ -n "${PULID_COMMIT:-}" ]]; then
    echo "[LDC ComfyUI] Checking out PULID_COMMIT=${PULID_COMMIT}"
    git -C "${pulid_dir}" fetch --depth 1 origin "${PULID_COMMIT}" || true
    git -C "${pulid_dir}" checkout -q "${PULID_COMMIT}"
  fi
  echo "[LDC ComfyUI] PuLID Commit: $(git -C "${pulid_dir}" rev-parse HEAD 2>/dev/null || echo 'unknown')"

  if [[ -f "${pulid_dir}/requirements.txt" ]]; then
    pip install -q -r "${pulid_dir}/requirements.txt"
  fi
  pip install -q facexlib timm einops ftfy
  pip install -q --no-deps facenet-pytorch
  patch_pulid_for_comfy_049 "${pulid_dir}"

  # 3. Shared model cache in $LDC_DATA_ROOT/00_models_cache/
  local cache_root="${LDC_DATA_ROOT}/00_models_cache"
  local antelope_dir="${cache_root}/insightface/models/antelopev2"
  local required_onnx=("1k3d68.onnx" "2d106det.onnx" "genderage.onnx" "glintr100.onnx" "scrfd_10g_bnkps.onnx")
  local missing_onnx=0
  for f in "${required_onnx[@]}"; do
    if [[ ! -s "${antelope_dir}/${f}" ]]; then
      missing_onnx=1
      break
    fi
  done

  # Estimate disk space strictly for missing (uncached) weights
  local needed_gb=0
  [[ ! -s "${cache_root}/unet/flux1-dev.safetensors" ]] && needed_gb=$((needed_gb + 12))
  [[ ! -s "${cache_root}/clip/t5xxl_fp8_e4m3fn.safetensors" ]] && needed_gb=$((needed_gb + 5))
  [[ ! -s "${cache_root}/clip/clip_l.safetensors" ]] && needed_gb=$((needed_gb + 1))
  [[ ! -s "${cache_root}/vae/ae.safetensors" ]] && needed_gb=$((needed_gb + 1))
  [[ ! -s "${cache_root}/pulid/pulid_flux_v0.9.1.safetensors" ]] && needed_gb=$((needed_gb + 2))
  [[ "${missing_onnx}" -eq 1 ]] && needed_gb=$((needed_gb + 1))
  if [[ "${BENCH_MODELS}" -eq 1 ]]; then
    [[ ! -s "${cache_root}/diffusion_models/z_image_turbo_bf16.safetensors" ]] && needed_gb=$((needed_gb + 13))
    [[ ! -s "${cache_root}/text_encoders/qwen_3_4b.safetensors" ]] && needed_gb=$((needed_gb + 8))
    [[ ! -s "${cache_root}/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors" ]] && needed_gb=$((needed_gb + 21))
    [[ ! -s "${cache_root}/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors" ]] && needed_gb=$((needed_gb + 10))
    [[ ! -s "${cache_root}/vae/qwen_image_vae.safetensors" ]] && needed_gb=$((needed_gb + 1))
    [[ ! -s "${cache_root}/diffusion_models/flux1-krea-dev_fp8_scaled.safetensors" ]] && needed_gb=$((needed_gb + 12))
  fi

  if [[ "${needed_gb}" -eq 0 ]]; then
    echo "[LDC Disk] All required model weights already cached; skipping disk space check."
  else
    local threshold="${LDC_MIN_FREE_GB:-$((needed_gb + 3))}"
    check_disk_space "${LDC_DATA_ROOT}" "${threshold}"
  fi

  local unet_url="${LDC_FLUX_UNET_URL:-https://huggingface.co/Kijai/flux-fp8/resolve/main/flux1-dev-fp8.safetensors}"
  local t5_url="${LDC_FLUX_T5_URL:-https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors}"
  local clip_l_url="${LDC_FLUX_CLIPL_URL:-https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors}"
  local vae_url="${LDC_FLUX_VAE_URL:-https://huggingface.co/ffxvs/vae-flux/resolve/main/ae.safetensors}"
  local vae_fallback="https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors"
  local pulid_url="${LDC_PULID_URL:-https://huggingface.co/guozinan/PuLID/resolve/main/pulid_flux_v0.9.1.safetensors}"
  local antelope_url="${LDC_ANTELOPE_URL:-https://huggingface.co/MonsterMMORPG/tools/resolve/main/antelopev2.zip}"
  local antelope_fallback="https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip"

  download_if_missing "${cache_root}/unet/flux1-dev.safetensors" "${unet_url}"
  download_if_missing "${cache_root}/clip/t5xxl_fp8_e4m3fn.safetensors" "${t5_url}"
  download_if_missing "${cache_root}/clip/clip_l.safetensors" "${clip_l_url}"
  download_if_missing "${cache_root}/vae/ae.safetensors" "${vae_url}" "${vae_fallback}"
  download_if_missing "${cache_root}/pulid/pulid_flux_v0.9.1.safetensors" "${pulid_url}"

  if [[ "${missing_onnx}" -eq 1 ]]; then
    local zip_path="/tmp/antelopev2.zip"
    local unzip_tmp="/tmp/antelopev2_unpack"
    download_if_missing "${zip_path}" "${antelope_url}" "${antelope_fallback}"
    rm -rf "${unzip_tmp}"
    mkdir -p "${unzip_tmp}" "${antelope_dir}"
    unzip -q -o "${zip_path}" -d "${unzip_tmp}"
    find "${unzip_tmp}" -type f -name '*.onnx' -exec mv -f {} "${antelope_dir}/" \;
    rm -rf "${unzip_tmp}" "${zip_path}"
    for f in "${required_onnx[@]}"; do
      if [[ ! -s "${antelope_dir}/${f}" ]]; then
        echo "[LDC Cache] ERROR: Missing ${antelope_dir}/${f} after unzip" >&2
        return 1
      fi
    done
  else
    echo "[LDC Cache] Hit: ${antelope_dir} (5/5 onnx)"
  fi

  # Symlink shared weights into ComfyUI/models/
  mkdir -p \
    "${COMFYUI_DIR}/models/unet" \
    "${COMFYUI_DIR}/models/diffusion_models" \
    "${COMFYUI_DIR}/models/clip" \
    "${COMFYUI_DIR}/models/text_encoders" \
    "${COMFYUI_DIR}/models/vae" \
    "${COMFYUI_DIR}/models/pulid" \
    "${COMFYUI_DIR}/models/insightface/models"

  ln -sfn "${cache_root}/unet/flux1-dev.safetensors" "${COMFYUI_DIR}/models/unet/flux1-dev.safetensors"
  ln -sfn "${cache_root}/unet/flux1-dev.safetensors" "${COMFYUI_DIR}/models/diffusion_models/flux1-dev.safetensors"
  ln -sfn "${cache_root}/clip/t5xxl_fp8_e4m3fn.safetensors" "${COMFYUI_DIR}/models/clip/t5xxl_fp8_e4m3fn.safetensors"
  ln -sfn "${cache_root}/clip/clip_l.safetensors" "${COMFYUI_DIR}/models/clip/clip_l.safetensors"
  ln -sfn "${cache_root}/clip/t5xxl_fp8_e4m3fn.safetensors" "${COMFYUI_DIR}/models/text_encoders/t5xxl_fp8_e4m3fn.safetensors"
  ln -sfn "${cache_root}/clip/clip_l.safetensors" "${COMFYUI_DIR}/models/text_encoders/clip_l.safetensors"
  ln -sfn "${cache_root}/vae/ae.safetensors" "${COMFYUI_DIR}/models/vae/ae.safetensors"
  ln -sfn "${cache_root}/pulid/pulid_flux_v0.9.1.safetensors" "${COMFYUI_DIR}/models/pulid/pulid_flux_v0.9.1.safetensors"
  ln -sfn "${antelope_dir}" "${COMFYUI_DIR}/models/insightface/models/antelopev2"

  if [[ "${BENCH_MODELS}" -eq 1 ]]; then
    echo "[LDC Bench] Provisioning benchmark models (z_image_turbo, qwen_image, flux_krea)..."
    local z_unet="https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/diffusion_models/z_image_turbo_bf16.safetensors"
    local z_clip="https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors"
    local q_unet="https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors"
    local q_clip="https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"
    local q_vae="https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/vae/qwen_image_vae.safetensors"
    local k_unet="https://huggingface.co/Comfy-Org/Flux-1-Krea-Dev/resolve/main/split_files/diffusion_models/flux1-krea-dev_fp8_scaled.safetensors"

    download_if_missing "${cache_root}/diffusion_models/z_image_turbo_bf16.safetensors" "${z_unet}"
    download_if_missing "${cache_root}/text_encoders/qwen_3_4b.safetensors" "${z_clip}"
    download_if_missing "${cache_root}/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors" "${q_unet}"
    download_if_missing "${cache_root}/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors" "${q_clip}"
    download_if_missing "${cache_root}/vae/qwen_image_vae.safetensors" "${q_vae}"
    download_if_missing "${cache_root}/diffusion_models/flux1-krea-dev_fp8_scaled.safetensors" "${k_unet}"

    for f in z_image_turbo_bf16.safetensors qwen_image_2512_fp8_e4m3fn.safetensors flux1-krea-dev_fp8_scaled.safetensors; do
      ln -sfn "${cache_root}/diffusion_models/${f}" "${COMFYUI_DIR}/models/diffusion_models/${f}"
      ln -sfn "${cache_root}/diffusion_models/${f}" "${COMFYUI_DIR}/models/unet/${f}"
    done
    for f in qwen_3_4b.safetensors qwen_2.5_vl_7b_fp8_scaled.safetensors; do
      ln -sfn "${cache_root}/text_encoders/${f}" "${COMFYUI_DIR}/models/text_encoders/${f}"
      ln -sfn "${cache_root}/text_encoders/${f}" "${COMFYUI_DIR}/models/clip/${f}"
    done
    ln -sfn "${cache_root}/vae/qwen_image_vae.safetensors" "${COMFYUI_DIR}/models/vae/qwen_image_vae.safetensors"
  fi

  # 4. Headless ComfyUI launch & node-level health check
  if ! curl -sf "http://127.0.0.1:8188/system_stats" >/dev/null 2>&1; then
    echo "[LDC ComfyUI] Launching headless ComfyUI on 127.0.0.1:8188 (log: /tmp/comfyui.log)"
    nohup python3 "${COMFYUI_DIR}/main.py" --listen 127.0.0.1 --port 8188 >/tmp/comfyui.log 2>&1 &
  else
    echo "[LDC ComfyUI] Existing ComfyUI instance detected on 127.0.0.1:8188"
  fi

  echo "[LDC ComfyUI] Waiting for /object_info with required nodes (max 120s)..."
  local deadline=$((SECONDS + 120))
  while [[ ${SECONDS} -lt ${deadline} ]]; do
    if BENCH_MODELS="${BENCH_MODELS}" python3 -c '
import json, os, urllib.request
req = urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=3)
data = json.loads(req.read().decode("utf-8"))
required = ["FluxGuidance", "PulidFluxModelLoader", "ApplyPulidFlux"]
if os.environ.get("BENCH_MODELS") == "1":
    required += [
        "UNETLoader", "CLIPLoader", "DualCLIPLoader", "VAELoader",
        "KSampler", "ModelSamplingAuraFlow", "ConditioningZeroOut", "EmptySD3LatentImage",
    ]
missing = [k for k in required if k not in data]
if missing:
    raise SystemExit("missing:" + ",".join(missing))
' 2>/dev/null; then
      echo "[LDC ComfyUI] ALL REQUIRED NODES READY"
      return 0
    fi
    sleep 2
  done

  echo "[LDC ComfyUI] ERROR: Timed out or missing required nodes on 127.0.0.1:8188/object_info" >&2
  if [[ -f /tmp/comfyui.log ]]; then
    echo "=== /tmp/comfyui.log (tail -n 80) ===" >&2
    tail -n 80 /tmp/comfyui.log >&2 || true
  fi
  return 1
}

if [[ "${EXTRA}" == "m4a" || "${EXTRA}" == "m4b" ]]; then
  if [[ "${LDC_SKIP_COMFYUI:-0}" != "1" ]]; then
    setup_comfyui_and_models
  else
    echo "[LDC ComfyUI] Skipping ComfyUI setup because LDC_SKIP_COMFYUI=1"
  fi
fi

python3 -c '
import importlib
pkgs = ["torch", "numpy", "ml_dtypes", "onnx", "insightface", "pyiqa"]
parts = []
for p in pkgs:
    try:
        m = importlib.import_module(p)
        parts.append(f"{p}={getattr(m, \"__version__\", \"ok\")}")
    except ImportError:
        parts.append(f"{p}=missing")
print("[LDC Env Snapshot]", " | ".join(parts))
'

if [[ $# -eq 0 ]]; then
  echo "[LDC Colab Entrypoint] Environment ready. No command provided."
  exit 0
fi

echo "[LDC Colab Entrypoint] Executing: $*"
exec "$@"
