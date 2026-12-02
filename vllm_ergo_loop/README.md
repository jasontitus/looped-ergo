# `vllm-ergo-loop` — Zero-Fork `vLLM` Plugin for Looped `Amazon-FMR/Ergo`

Standalone `vllm.general_plugins` package adding recurrent depth (`T = 1..8+`) and `LoopCD-Hidden` (`arXiv:2610.02185`) to `Amazon-FMR/Ergo` (`ErgoForCausalLM`) and community quantized checkpoints (`MXFP4`, `MXFP8`, `NVFP4`, `compressed-tensors` INT4/W4A16/FP8, `GPTQ-Marlin`, `AWQ-Marlin`, `--quantization online`).

## Install into Active `vLLM` Environment

Requires a `vLLM` build with `vllm.models.ergo` support (e.g., `vllm/vllm-openai:amazon-fmr-ergo` or `vLLM` nightly with PR `#71117` merged):

```bash
pip install --no-build-isolation --no-deps -e ./vllm_ergo_loop
```

## Day-0 Smoke Test on Any Small Quant (Zero Adapter Needed)

Before training an adapter, test recurrent KV cache isolation, VRAM headroom, throughput, and Gate 0 (`T=2(zero) == T=1` bitwise identity) immediately on any quantized Ergo checkpoint:

```bash
export VLLM_USE_RUST_FRONTEND=1
ERGO_LOOP_DIR=zero \
ERGO_LOOP_DEPTH=2 \
vllm serve <org/Ergo-Quant-Repo> \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser ergo \
  --reasoning-parser ergo \
  --max-model-len 65536
```

## Serve with a Trained Loop Adapter + `LoopCD-Hidden` + `Ergo-dspark`

```bash
export VLLM_USE_RUST_FRONTEND=1
ERGO_LOOP_DIR=/path/to/ergo-loop-adapter \
ERGO_LOOP_DEPTH=2 \
ERGO_LOOP_CD_OMEGA=0.25 \
ERGO_LOOP_CD_REF=prev \
vllm serve Amazon-FMR/Ergo \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --async-scheduling \
  --enable-auto-tool-choice \
  --tool-call-parser ergo \
  --tool-strict-level function \
  --reasoning-parser ergo \
  --worker-extension-cls vllm_ergo_loop.worker_ext.LoopedErgoWorkerExtension \
  --speculative-config '{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","num_speculative_tokens":8,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
  --draft-kv-pool
```

> **Note:** On upstream `vLLM` nightly (`PR #71117`) outside the `amazon-fmr-ergo` container, `Ergo-dspark` uses `"method": "dflash"` without `--draft-kv-pool` (`install_cuda.sh` auto-detects both).

## Configuration via `config.json` / `--hf-overrides`

In addition to environment variables, loop settings can be embedded directly in `config.json` or passed via `--hf-overrides` (keeping `arch == "ErgoForCausalLM"` or explicitly selecting `LoopedErgoForCausalLM`):

```bash
vllm serve <org/Ergo-Quant-Repo> \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --hf-overrides '{"looped_ergo":{"loop_dir":"org/ergo-loop-adapters:step_1000","depth":2,"cd_omega":0.25}}'
```

## Live Worker RPC (`LoopedErgoWorkerExtension`)

When started with `worker_extension_cls="vllm_ergo_loop.worker_ext.LoopedErgoWorkerExtension"`:

```python
llm.collective_rpc("get_loop_status")
llm.collective_rpc("set_loop_cd_omega", args=(0.30,))      # CUDA-graph safe in-place buffer update
llm.collective_rpc("set_loop_cd_thinking", args=(True,))   # CUDA-graph safe in-place buffer update
llm.collective_rpc("reload_loop_adapters", args=("/path/to/new_step",))  # In-place copy_from_()
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ERGO_LOOP_DIR` | *(disabled)* | Path to `sushi-ergo-loop-v1` export dir, `kforge` `loop/` dir, `ckpt_*.safetensors`, `org/repo[:path]`, or `zero` |
| `ERGO_LOOP_DEPTH` | *(adapter `passes`, or `2` for `zero`)* | Recurrent core passes `T >= 1` (`1` = stock base bitwise) |
| `ERGO_LOOP_ZERO` | `0` | `1` zeroes all entry/mixer gates & LoRA-B weights for Gate 0 identity checks |
| `ERGO_LOOP_CD_OMEGA` | `0.0` | `LoopCD-Hidden` extrapolation weight (`>= 0.0`) |
| `ERGO_LOOP_CD_REF` | `prev` | `"prev"` (`s_{T-2}`) or `"first"` (`s_0`) |
| `ERGO_LOOP_CD_RMS_MATCH` | `1` | Per-token RMS matching back to `s_{T-1}` |
| `ERGO_LOOP_CD_OUTLIER_THRESH` | `0.0` | Massive-outlier channel guard threshold (`|x| > thresh * rms(x)`) |
| `ERGO_LOOP_ANCHOR_ONLY` | `0` | `1` zeroes `gs` and `a[:D]` (`exl3_mlx.loop.anchor_only_loop` ablation) |
| `ERGO_LOOP_CLAMP_PASS_IDX` | *(unset)* | Optional cap on recurrent pass-conditioning slot index |
| `ERGO_LOOP_CORE_START` / `ERGO_LOOP_CORE_END` | `32` / `48` | Core layer span override `[start, end)` (must be set together) |
| `ERGO_LOOP_THINKING` | `1` | Engine-wide toggle gating `LoopCD-Hidden` |
| `ERGO_LOOP_THINK_START_ID` / `ERGO_LOOP_THINK_END_ID` | *(unset)* | Optional token IDs restricting `LoopCD-Hidden` to `<think>...</think>` spans |

For multi-node Ray clusters, export:
```bash
export VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY="ERGO_LOOP_,VLLM_LOOPED_,CUDA_,NCCL_,GLOO_,TP_,PYTORCH_,TORCH_,FLASHINFER_"
```
