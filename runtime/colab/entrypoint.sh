#!/usr/bin/env bash
# Stateless Colab entrypoint: installs deps, provisions ComfyUI + cached weights,
# verifies required nodes on 127.0.0.1:8188, and runs the target `ldc` command.
set -euo pipefail

EXTRA=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --extra)
      EXTRA="$2"
      shift 2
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

# Pin numpy<2.0.0 globally so InsightFace / ONNXRuntime ABI stays intact on Colab
PIP_CONSTRAINTS="/tmp/ldc_pip_constraints.txt"
printf "numpy<2.0.0\n" > "${PIP_CONSTRAINTS}"

if [[ -n "$EXTRA" ]]; then
  echo "[LDC Colab Entrypoint] Installing package with extra: [${EXTRA}]"
  pip install -q -c "${PIP_CONSTRAINTS}" -e ".[${EXTRA}]"
else
  pip install -q -c "${PIP_CONSTRAINTS}" -e "."
fi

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
  echo "[LDC Cache] Downloading -> ${dest}"
  if curl -fL --retry 3 --retry-delay 3 -C - -o "${part}" "${primary_url}"; then
    mv -f "${part}" "${dest}"
    return 0
  fi

  if [[ -n "${fallback_url}" ]]; then
    echo "[LDC Cache] Primary failed, trying fallback -> ${fallback_url}"
    rm -f "${part}"
    if curl -fL --retry 3 --retry-delay 3 -C - -o "${part}" "${fallback_url}"; then
      mv -f "${part}" "${dest}"
      return 0
    fi
  fi

  rm -f "${part}"
  echo "[LDC Cache] ERROR: Failed to download ${dest}" >&2
  return 1
}

setup_comfyui_and_models() {
  # 1. Idempotent ComfyUI installation
  if [[ ! -d "${COMFYUI_DIR}" ]]; then
    echo "[LDC ComfyUI] Cloning ComfyUI into ${COMFYUI_DIR}"
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFYUI_DIR}"
  fi

  if [[ -f "${COMFYUI_DIR}/requirements.txt" ]]; then
    echo "[LDC ComfyUI] Installing ComfyUI requirements (preserving CUDA torch & numpy<2)"
    local filtered_req="/tmp/comfy_reqs_filtered.txt"
    grep -viE '^(torch|torchvision|torchaudio)([<>=!~ ]|$)' "${COMFYUI_DIR}/requirements.txt" > "${filtered_req}" || true
    pip install -q -c "${PIP_CONSTRAINTS}" -r "${filtered_req}"
  fi

  if [[ "${HAS_GPU}" -eq 1 ]]; then
    pip install -q -c "${PIP_CONSTRAINTS}" onnxruntime-gpu
  fi
  pip install -q -c "${PIP_CONSTRAINTS}" "ml_dtypes>=0.5.0"

  # 2. Custom node: ComfyUI_PuLID_Flux_ll
  local pulid_dir="${COMFYUI_DIR}/custom_nodes/ComfyUI_PuLID_Flux_ll"
  if [[ ! -d "${pulid_dir}" ]]; then
    echo "[LDC ComfyUI] Installing ComfyUI_PuLID_Flux_ll into ${pulid_dir}"
    git clone --depth 1 https://github.com/lldacing/ComfyUI_PuLID_Flux_ll "${pulid_dir}"
  fi
  if [[ -f "${pulid_dir}/requirements.txt" ]]; then
    pip install -q -c "${PIP_CONSTRAINTS}" -r "${pulid_dir}/requirements.txt"
  fi
  pip install -q -c "${PIP_CONSTRAINTS}" facexlib timm einops ftfy
  pip install -q --no-deps facenet-pytorch

  # 3. Shared model cache in $LDC_DATA_ROOT/00_models_cache/ (no-HF-token public mirrors)
  local cache_root="${LDC_DATA_ROOT}/00_models_cache"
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

  local antelope_dir="${cache_root}/insightface/models/antelopev2"
  local required_onnx=("1k3d68.onnx" "2d106det.onnx" "genderage.onnx" "glintr100.onnx" "scrfd_10g_bnkps.onnx")
  local missing_onnx=0
  for f in "${required_onnx[@]}"; do
    if [[ ! -s "${antelope_dir}/${f}" ]]; then
      missing_onnx=1
      break
    fi
  done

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

  # Symlink cached weights into ComfyUI/models/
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
    if python3 -c '
import json, urllib.request
req = urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=3)
data = json.loads(req.read().decode("utf-8"))
required = ("FluxGuidance", "PulidFluxModelLoader", "ApplyPulidFlux")
missing = [k for k in required if k not in data]
if missing:
    raise SystemExit("missing:" + ",".join(missing))
' 2>/dev/null; then
      echo "[LDC ComfyUI] Ready! Verified nodes: FluxGuidance, PulidFluxModelLoader, ApplyPulidFlux"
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

if [[ $# -eq 0 ]]; then
  echo "[LDC Colab Entrypoint] Environment ready. No command provided."
  exit 0
fi

echo "[LDC Colab Entrypoint] Executing: $*"
exec "$@"
