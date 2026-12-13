#!/usr/bin/env bash
# ==============================================================================
# CausalVisMem v2.1 — One-Click BUPT "人人有算力" Open-Weight GPU Eval Launcher
# ==============================================================================
# Deploys an open-weight VLM (Qwen3-VL-8B-Instruct / InternVL3-8B) via local vLLM
# on a single 24GB/40GB/80GB GPU node (RTX 4090 / A100) and evaluates at ¥0 API cost:
#   Stage 1: Full 9-scenario v2.1 Frozen Test (5 core archs x 5 diagnostic arms + 44 CFs)
#   Stage 2: Multimodal Dense Retrieval (BGE-M3 + SigLIP2) + No-Session-Hint Stress Test + Fair LLM-Mem0
#   Stage 3: Official `mem0ai` library baseline (optional, if `mem0ai` is installed)
#
# Usage:
#   bash scripts/bupt_gpu_eval.sh Qwen/Qwen3-VL-8B-Instruct 8000 1
#   bash scripts/bupt_gpu_eval.sh OpenGVLab/InternVL3-8B 8000 0
# ==============================================================================
set -euo pipefail

MODEL_ID="${1:-Qwen/Qwen3-VL-8B-Instruct}"
PORT="${2:-8000}"
RUN_EXTERNAL="${3:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.96}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-240}"
SHORT_NAME="$(basename "$MODEL_ID")"

# Model-specific 24 GB VRAM tested vLLM flags (synchronized with REPRODUCIBILITY.md Section 3.2)
VLLM_EXTRA_ARGS=()
case "${MODEL_ID}" in
  *InternVL*|*internvl*)
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
    VLLM_EXTRA_ARGS+=(--chat-template-content-format string --hf-overrides '{"max_dynamic_patch":3}')
    ;;
  *)
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-18432}"
    VLLM_EXTRA_ARGS+=(--max-num-seqs "${MAX_NUM_SEQS:-2}")
    ;;
esac

# Keep HF cache on scratch disk if available
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export VLLM_API_KEY="${VLLM_API_KEY:-local-vllm-key}"

# Reject an already-occupied port before launching vLLM so readiness is never attributed to a stale service!
if ! python -c "import socket, sys; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0); s.bind(('127.0.0.1', int(sys.argv[1]))); s.close()" "${PORT}" 2>/dev/null; then
  echo "ERROR: Port ${PORT} on 127.0.0.1 is already occupied! Choose a free port or stop the existing process first."
  exit 1
fi
if curl -sf --connect-timeout 1 --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: An HTTP service is already responding on 127.0.0.1:${PORT}/health before vLLM launch!"
  exit 1
fi

# Generate private temporary port-matched local-vLLM-only providers config (zero shared /tmp path, zero secrets!)
VLLM_PID=""
RUNTIME_PROV="$(mktemp "${TMPDIR:-/tmp}/cvm_local_vllm.XXXXXX.yaml")"
chmod 600 "${RUNTIME_PROV}"
trap 'if [ -n "${VLLM_PID}" ]; then kill "${VLLM_PID}" 2>/dev/null || true; fi; rm -f "${RUNTIME_PROV}"' EXIT

cat > "${RUNTIME_PROV}" <<EOF
providers:
  local_vllm:
    base_url: "http://127.0.0.1:${PORT}/v1"
    api_key_env: "VLLM_API_KEY"
    max_concurrency: 16
    models:
      ${SHORT_NAME}: { input_per_m: 0.00, output_per_m: 0.00, vision: true }
roles:
  judge_primary:
    provider: "local_vllm"
    model: "${SHORT_NAME}"
  judge_secondary:
    provider: "local_vllm"
    model: "${SHORT_NAME}"
EOF

echo "[1/4] Starting vLLM server for ${MODEL_ID} on port ${PORT}..."
python -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_ID}" \
  --served-model-name "${SHORT_NAME}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --limit-mm-per-prompt '{"image": 24}' \
  --enable-prefix-caching \
  --trust-remote-code \
  --api-key "${VLLM_API_KEY}" \
  "${VLLM_EXTRA_ARGS[@]}" \
  > "vllm_${SHORT_NAME}.log" 2>&1 &
VLLM_PID=$!

echo "[2/4] Waiting for vLLM health + served-model verification (strict ${STARTUP_TIMEOUT}s wall-clock deadline)..."
READY=0
DEADLINE=$((SECONDS + STARTUP_TIMEOUT))
while [ "${SECONDS}" -lt "${DEADLINE}" ]; do
  # Verify our newly launched child process is still alive BEFORE trusting any HTTP health probe!
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM process (PID ${VLLM_PID}) exited prematurely! Last 60 lines of vllm_${SHORT_NAME}.log:"
    tail -n 60 "vllm_${SHORT_NAME}.log" || true
    exit 1
  fi
  REM=$((DEADLINE - SECONDS))
  if [ "${REM}" -le 0 ]; then
    break
  fi
  MAX_T=$((REM < 5 ? REM : 5))
  CONN_T=$((REM < 2 ? REM : 2))
  if curl -sf --connect-timeout "${CONN_T}" --max-time "${MAX_T}" "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    MODELS_JSON="$(curl -sf --connect-timeout "${CONN_T}" --max-time "${MAX_T}" -H "Authorization: Bearer ${VLLM_API_KEY}" "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null || true)"
    if kill -0 "${VLLM_PID}" 2>/dev/null && printf '%s' "${MODELS_JSON}" | python -c "import json, sys; target = sys.argv[1]; data = json.load(sys.stdin); ids = [m.get('id') for m in data.get('data', [])]; sys.exit(0 if target in ids else 1)" "${SHORT_NAME}" 2>/dev/null; then
      if [ "${SECONDS}" -le "${DEADLINE}" ]; then
        READY=1
        echo "vLLM server (PID ${VLLM_PID}) is ready on port ${PORT} and serving '${SHORT_NAME}'!"
      fi
      break
    fi
  fi
  REM=$((DEADLINE - SECONDS))
  if [ "${REM}" -le 0 ]; then
    break
  fi
  sleep $((REM < 2 ? REM : 2))
done
if [ "${READY}" != "1" ]; then
  echo "ERROR: vLLM server failed to become ready serving '${SHORT_NAME}' within ${STARTUP_TIMEOUT}s wall-clock limit! Last 60 lines of vllm_${SHORT_NAME}.log:"
  tail -n 60 "vllm_${SHORT_NAME}.log" || true
  exit 1
fi

echo "[3/4] Running CausalVisMem v2.1 Clean Frozen Test (9 scenarios, 159 QA, 5 core archs, 5 arms + 44 CFs)..."
python -u -m src.eval_harness \
  --release-dir data/release_v21 \
  --providers "${RUNTIME_PROV}" \
  --provider local_vllm \
  --model "${SHORT_NAME}" \
  --archs oracle full_context caption_rag rawpixel_delivery visstatemem \
  --arms full text_blind caption_only memory_blind \
  --max-budget-usd 1.0 \
  --run-id "frozen_test_v21_${SHORT_NAME}_core5"

if [ "${RUN_EXTERNAL}" = "1" ]; then
  echo "[4/4] Running Multimodal Dense Retrieval (BGE-M3 + SigLIP2), No-Session-Hint Stress Test & Fair LLM-Mem0..."
  MODES="dense_rawpixel dense_visstatemem dense_rawpixel_nohint dense_visstatemem_nohint fair_mem0_text fair_mem0_pixels"
  if python -c "import mem0" >/dev/null 2>&1; then
    MODES="${MODES} mem0ai_official"
  fi
  # Run dense encoders (BGE-M3 + SigLIP2) on CPU so vLLM retains 100% GPU VRAM on 24 GB nodes
  CUDA_VISIBLE_DEVICES="" python -u scripts/run_external_baselines.py \
    --release-dir data/release_v21 \
    --providers "${RUNTIME_PROV}" \
    --provider local_vllm \
    --model "${SHORT_NAME}" \
    --modes ${MODES} \
    --text-encoder BAAI/bge-m3 \
    --vision-encoder google/siglip2-base-patch16-384 \
    --max-budget-usd 1.0 \
    --run-id "frozen_test_v21_${SHORT_NAME}_external"
fi

echo "Done! Copy results/frozen_test_v21_${SHORT_NAME}_* back and run: python scripts/recompute_v21_assets.py"
