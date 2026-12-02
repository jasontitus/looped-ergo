#!/usr/bin/env bash
# One-command NVIDIA CUDA / vLLM installer & launcher for Looped Amazon Ergo (`ErgoForCausalLM`).
#
# Works with:
#   - Official `Amazon-FMR/Ergo` (MXFP4, 626 GB), `Amazon-FMR/Ergo-mxfp8`, `Amazon-FMR/Ergo-bf16`
#   - Community small quants (`NVFP4`, `compressed-tensors` INT4/W4A16, `GPTQ-Marlin`, `AWQ-Marlin`)
#   - Official container `vllm/vllm-openai:amazon-fmr-ergo` or vLLM nightly with PR #71117
#
# Options (via env vars):
#   MODEL_REPO=Amazon-FMR/Ergo  HF repo ID or local directory of regular or quantized Ergo
#   LOOP_CKPT=zero|/path        Loop adapter path, `org/repo[:path]`, or `zero` (day-0 smoke/identity mode)
#   LOOP_DEPTH=<int>            Optional recurrent core passes override (defaults to adapter `passes`, or `2` for `zero`)
#   LOOP_CD_OMEGA=0.0           LoopCD-Hidden extrapolation strength (e.g. 0.25)
#   TP=auto|1|2|4|8|16          Tensor-parallel degree (`--enable-expert-parallel` auto-enabled for TP > 1)
#   ENABLE_DSPARK=0|1           Enable native 5-layer `Amazon-FMR/Ergo-dspark` speculative decoding
#   PORT=8000                   OpenAI-compatible HTTP port (`NO_SERVE=1` to install without launching)
set -euo pipefail

if [ "$(uname -s)" = "Darwin" ]; then
  echo "ERROR: install_cuda.sh is for Linux NVIDIA CUDA / vLLM servers." >&2
  echo "       On Apple Silicon Macs (once sushi adds Ergo support), use ./install_mac.sh." >&2
  exit 1
fi

INSTALL_DIR="${INSTALL_DIR:-$HOME/.ergo-loop}"
BIN_LINK_DIR="${BIN_LINK_DIR:-$HOME/.local/bin}"
REPO_ARCHIVE_URL="${REPO_ARCHIVE_URL:-https://github.com/jasontitus/looped-ergo/archive/refs/heads/main.tar.gz}"

# 1. Locate active Python + vLLM environment (safely stripping any shebang flags like `-s` or `-u`)
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  PY="$VIRTUAL_ENV/bin/python"
  VLLM_BIN="${VLLM_BIN:-$VIRTUAL_ENV/bin/vllm}"
elif command -v vllm >/dev/null 2>&1; then
  VLLM_BIN="$(command -v vllm)"
  SHEBANG_PY="$(head -n1 "$VLLM_BIN" | sed 's/^#! *//; s/^\/usr\/bin\/env *//' | awk '{print $1}')"
  if [ -n "$SHEBANG_PY" ] && command -v "$SHEBANG_PY" >/dev/null 2>&1; then
    PY="$(command -v "$SHEBANG_PY")"
  else
    PY="$(command -v python3)"
  fi
else
  echo "ERROR: 'vllm' not found in PATH or active VIRTUAL_ENV." >&2
  echo "       Use the official day-0 Ergo container: vllm/vllm-openai:amazon-fmr-ergo" >&2
  echo "       or install vLLM nightly with Ergo support (vllm-project/vllm#71117)." >&2
  exit 1
fi

if ! "$PY" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm.models.ergo') else 1)" >/dev/null 2>&1; then
  echo "ERROR: Installed vLLM ($("$PY" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown)) does not yet contain vllm.models.ergo." >&2
  echo "       Run inside docker image 'vllm/vllm-openai:amazon-fmr-ergo' or install vLLM nightly with PR #71117." >&2
  exit 1
fi

# Clamp auto-detected GPU count to largest power-of-two divisor of Ergo's 64 Q heads (64, 32, 16, 8, 4, 2, 1).
clamp_ergo_tp() {
  local n="${1:-1}"
  local cand
  for cand in 64 32 16 8 4 2 1; do
    if [ "$n" -ge "$cand" ]; then
      echo "$cand"
      return
    fi
  done
  echo 1
}

detect_tp() {
  local req="${1:-auto}"
  if [ "$req" != "auto" ] && [[ "$req" =~ ^[0-9]+$ ]] && [ "$req" -ge 1 ]; then
    if [ $((64 % req)) -ne 0 ]; then
      echo "ERROR: TP=$req does not divide Ergo's 64 attention heads (choose 1, 2, 4, 8, 16, 32, or 64)." >&2
      exit 1
    fi
    echo "$req"
    return
  fi
  if command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; then
    local rtp
    rtp="$(ray status 2>/dev/null | awk '/GPU/ {split($1,a,"/"); print int(a[2]); exit}' || true)"
    if [[ "${rtp:-}" =~ ^[0-9]+$ ]] && [ "$rtp" -ge 1 ]; then
      clamp_ergo_tp "$rtp"
      return
    fi
  fi
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    local cvd_count
    cvd_count="$(printf '%s' "$CUDA_VISIBLE_DEVICES" | awk -F',' '{n=0; for(i=1;i<=NF;i++) if($i!="") n++; print n}')"
    if [[ "$cvd_count" =~ ^[0-9]+$ ]] && [ "$cvd_count" -ge 1 ]; then
      clamp_ergo_tp "$cvd_count"
      return
    fi
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local smi_out
    if smi_out="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)"; then
      local gcount
      gcount="$(printf '%s\n' "$smi_out" | awk 'NF>0 {n++} END {print n+0}')"
      if [ "$gcount" -ge 1 ]; then
        clamp_ergo_tp "$gcount"
        return
      fi
    fi
  fi
  echo 4
}

TP_DETECTED="$(detect_tp "${TP:-auto}")"
mkdir -p "$INSTALL_DIR" "$BIN_LINK_DIR"

# 2. Stage `vllm_ergo_loop` permanently inside `$INSTALL_DIR/vllm_ergo_loop` (works from local checkout OR `curl | bash`)
SRC_SCRIPT="${BASH_SOURCE[0]:-}"
LOCAL_CHECKOUT=""
if [ -n "$SRC_SCRIPT" ] && [ -f "$(dirname "$SRC_SCRIPT")/vllm_ergo_loop/pyproject.toml" ]; then
  LOCAL_CHECKOUT="$(cd "$(dirname "$SRC_SCRIPT")" && pwd)"
elif [ -f "./vllm_ergo_loop/pyproject.toml" ]; then
  LOCAL_CHECKOUT="$(pwd)"
fi

PLUGIN_DST="$INSTALL_DIR/vllm_ergo_loop"
if [ -n "$LOCAL_CHECKOUT" ]; then
  rm -rf "$PLUGIN_DST.tmp.$$"
  cp -R "$LOCAL_CHECKOUT/vllm_ergo_loop" "$PLUGIN_DST.tmp.$$"
  rm -rf "$PLUGIN_DST"
  mv "$PLUGIN_DST.tmp.$$" "$PLUGIN_DST"
elif [ ! -f "$PLUGIN_DST/pyproject.toml" ]; then
  echo "[ergo-cuda] Downloading looped-ergo plugin source to $INSTALL_DIR..."
  TMP_ARC="$INSTALL_DIR/src_tmp.$$"
  mkdir -p "$TMP_ARC"
  curl -fsSL "$REPO_ARCHIVE_URL" | tar xz -C "$TMP_ARC" --strip-components=1
  rm -rf "$PLUGIN_DST"
  mv "$TMP_ARC/vllm_ergo_loop" "$PLUGIN_DST"
  rm -rf "$TMP_ARC"
fi

echo "[ergo-cuda] Registering zero-fork vllm_ergo_loop plugin in $PY..."
if command -v uv >/dev/null 2>&1 && [ -n "${VIRTUAL_ENV:-}" ]; then
  uv pip install --python "$PY" --no-deps -e "$PLUGIN_DST"
else
  "$PY" -m pip install --no-build-isolation --no-deps -e "$PLUGIN_DST"
fi
"$PY" -c "import vllm_ergo_loop; print('[ergo-cuda] Verified vllm_ergo_loop import OK')"

MODEL_DEFAULT="${HF_MODEL_DIR:-${MODEL_REPO:-Amazon-FMR/Ergo}}"

# 3. Write reusable `ergo-vllm-serve` launcher with shell-escaped defaults + quoted heredoc body
LAUNCHER="$BIN_LINK_DIR/ergo-vllm-serve"
{
  printf '#!/usr/bin/env bash\nset -euo pipefail\n\n'
  printf 'DEFAULT_PY=%q\n' "$PY"
  printf 'DEFAULT_VLLM=%q\n' "$VLLM_BIN"
  printf 'DEFAULT_INSTALL_DIR=%q\n' "$INSTALL_DIR"
  printf 'DEFAULT_MODEL=%q\n' "$MODEL_DEFAULT"
  printf 'DEFAULT_TP=%q\n\n' "$TP_DETECTED"
  cat <<'EOF'
PY_BIN="${PY_BIN:-$DEFAULT_PY}"
VLLM_EXEC="${VLLM_EXEC:-$DEFAULT_VLLM}"

for cdir in "${CUDA_HOME:-}" /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda; do
  if [ -n "$cdir" ] && [ -x "$cdir/bin/nvcc" ]; then
    export CUDA_HOME="$cdir"
    export PATH="$cdir/bin:$PATH"
    break
  fi
done
if [ -n "${CUDA_HOME:-}" ] && [ ! -e "$CUDA_HOME/lib64/libcudart.so" ] && [ -e "$CUDA_HOME/lib64/libcudart.so.12" ]; then
  SHIM_LIB="$DEFAULT_INSTALL_DIR/cuda_lib_shim"
  mkdir -p "$SHIM_LIB"
  ln -sf "$CUDA_HOME/lib64/libcudart.so.12" "$SHIM_LIB/libcudart.so"
  export LIBRARY_PATH="$SHIM_LIB:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$SHIM_LIB:${LD_LIBRARY_PATH:-}"
fi

clamp_ergo_tp() {
  local n="${1:-1}"
  local cand
  for cand in 64 32 16 8 4 2 1; do
    if [ "$n" -ge "$cand" ]; then
      echo "$cand"
      return
    fi
  done
  echo 1
}

resolve_tp() {
  local req="${1:-auto}"
  if [ "$req" != "auto" ] && [[ "$req" =~ ^[0-9]+$ ]] && [ "$req" -ge 1 ]; then
    if [ $((64 % req)) -ne 0 ]; then
      echo "ERROR: TP=$req does not divide Ergo's 64 attention heads (choose 1, 2, 4, 8, 16, 32, or 64)." >&2
      exit 1
    fi
    echo "$req"
    return
  fi
  if command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; then
    local rtp
    rtp="$(ray status 2>/dev/null | awk '/GPU/ {split($1,a,"/"); print int(a[2]); exit}' || true)"
    if [[ "${rtp:-}" =~ ^[0-9]+$ ]] && [ "$rtp" -ge 1 ]; then
      clamp_ergo_tp "$rtp"
      return
    fi
  fi
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    local cvd_count
    cvd_count="$(printf '%s' "$CUDA_VISIBLE_DEVICES" | awk -F',' '{n=0; for(i=1;i<=NF;i++) if($i!="") n++; print n}')"
    if [[ "$cvd_count" =~ ^[0-9]+$ ]] && [ "$cvd_count" -ge 1 ]; then
      clamp_ergo_tp "$cvd_count"
      return
    fi
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local smi_out
    if smi_out="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null)"; then
      local gcount
      gcount="$(printf '%s\n' "$smi_out" | awk 'NF>0 {n++} END {print n+0}')"
      if [ "$gcount" -ge 1 ]; then
        clamp_ergo_tp "$gcount"
        return
      fi
    fi
  fi
  echo "$DEFAULT_TP"
}

export PYTHONPATH="$DEFAULT_INSTALL_DIR/vllm_ergo_loop${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

BASE_RAY_PREFIXES="ERGO_LOOP_,VLLM_LOOPED_,CUDA_,NCCL_,GLOO_,TP_,PYTORCH_,TORCH_,FLASHINFER_"
export VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="${VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY:+$VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY,}$BASE_RAY_PREFIXES"
BASE_RAY_VARS="PYTHONPATH,ERGO_LOOP_DIR,ERGO_LOOP_DEPTH,ERGO_LOOP_ZERO,ERGO_LOOP_CD_OMEGA,ERGO_LOOP_CD_REF,ERGO_LOOP_CD_THINKING,ERGO_LOOP_CD_RMS_MATCH,ERGO_LOOP_CD_OUTLIER_THRESH,ERGO_LOOP_THINK_START_ID,ERGO_LOOP_THINK_END_ID,ERGO_LOOP_CLAMP_PASS_IDX,ERGO_LOOP_ANCHOR_ONLY,ERGO_LOOP_CORE_START,ERGO_LOOP_CORE_END,CUDA_HOME,CUDA_PATH,LIBRARY_PATH,LD_LIBRARY_PATH,PATH"
export VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="${VLLM_RAY_EXTRA_ENV_VARS_TO_COPY:+$VLLM_RAY_EXTRA_ENV_VARS_TO_COPY,}$BASE_RAY_VARS"

export ERGO_LOOP_DIR="${LOOP_CKPT:-${ERGO_LOOP_DIR:-zero}}"
if [ -n "${LOOP_DEPTH:-${ERGO_LOOP_DEPTH:-}}" ]; then
  export ERGO_LOOP_DEPTH="${LOOP_DEPTH:-${ERGO_LOOP_DEPTH}}"
elif [ "$ERGO_LOOP_DIR" = "zero" ]; then
  export ERGO_LOOP_DEPTH="2"
else
  unset ERGO_LOOP_DEPTH || true
fi
export ERGO_LOOP_CD_OMEGA="${LOOP_CD_OMEGA:-${ERGO_LOOP_CD_OMEGA:-0.0}}"
export ERGO_LOOP_CD_REF="${LOOP_CD_REF:-${ERGO_LOOP_CD_REF:-prev}}"

MODEL="${HF_MODEL_DIR:-${MODEL_REPO:-$DEFAULT_MODEL}}"
PORT="${PORT:-8000}"
TP_SIZE="$(resolve_tp "${TP:-$DEFAULT_TP}")"
CTX="${MAX_MODEL_LEN:-65536}"
UTIL="${GPU_UTIL:-0.90}"

EXTRA_ARGS=(
  --enable-prefix-caching
  --async-scheduling
  --enable-auto-tool-choice
  --tool-call-parser ergo
  --tool-strict-level function
  --reasoning-parser ergo
)

# Ergo's per-expert output RMSNorm requires --enable-expert-parallel whenever TP > 1!
if [ "$TP_SIZE" -gt 1 ]; then
  EXTRA_ARGS+=(--enable-expert-parallel)
fi

if [ "${EXECUTOR_BACKEND:-}" = "ray" ] || { [ "$TP_SIZE" -gt 1 ] && command -v ray >/dev/null 2>&1 && ray status >/dev/null 2>&1; }; then
  EXTRA_ARGS+=(--distributed-executor-backend ray)
fi

if [ "${ENABLE_DSPARK:-0}" = "1" ]; then
  DSPARK_MODEL="${DSPARK_MODEL:-Amazon-FMR/Ergo-dspark}"
  SPEC_METHOD="${DSPARK_METHOD:-$("$PY_BIN" -c 'import inspect; from vllm.config import SpeculativeConfig; src = inspect.getsource(SpeculativeConfig); print("dspark" if "dspark" in src else "dflash")' 2>/dev/null || echo dspark)}"
  SPEC_JSON="$("$PY_BIN" -c 'import json,sys; print(json.dumps({"method":sys.argv[2],"model":sys.argv[1],"num_speculative_tokens":8,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}))' "$DSPARK_MODEL" "$SPEC_METHOD")"
  EXTRA_ARGS+=(--speculative-config "$SPEC_JSON")
  if "$VLLM_EXEC" serve --help 2>&1 | grep -q -- '--draft-kv-pool'; then
    EXTRA_ARGS+=(--draft-kv-pool)
  fi
fi

echo "[ergo-vllm-serve] Serving Looped Amazon Ergo on http://0.0.0.0:$PORT/v1"
echo "  model=$MODEL | adapter=$ERGO_LOOP_DIR | depth=${ERGO_LOOP_DEPTH:-auto} | cd_omega=$ERGO_LOOP_CD_OMEGA | TP=$TP_SIZE"
exec "$VLLM_EXEC" serve "$MODEL" \
  --served-model-name "${SERVED_MODEL_NAME:-ergo}" \
  --host "${HOST:-0.0.0.0}" --port "$PORT" \
  --tensor-parallel-size "$TP_SIZE" \
  "${EXTRA_ARGS[@]}" \
  --max-model-len "$CTX" \
  --gpu-memory-utilization "$UTIL" \
  "$@"
EOF
} > "$LAUNCHER"
chmod +x "$LAUNCHER"

echo "========================================================================"
echo " Looped Amazon Ergo (vllm_ergo_loop) installed!"
echo "   Plugin  : $PLUGIN_DST (registered in $PY)"
echo "   Launcher: $LAUNCHER (TP=$TP_DETECTED)"
echo ""
echo " Serve any quantized or full Ergo checkpoint:"
echo "   MODEL_REPO=<org/Ergo-Small-Quant> LOOP_CKPT=zero LOOP_DEPTH=2 $LAUNCHER"
echo "========================================================================"

if [ "${NO_SERVE:-0}" != "1" ]; then
  exec "$LAUNCHER" </dev/null
fi
