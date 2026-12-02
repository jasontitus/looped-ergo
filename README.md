# `looped-ergo`: Recurrent-Depth `vLLM` & `sushi` Support for `Amazon-FMR/Ergo`

Zero-fork **`vLLM` general plugin** (`vllm_ergo_loop`) and **`sushi` `--loop` integration** (`sushi-ergo-loop-v1`) for **[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo)** (`ErgoForCausalLM`, 1.1T total / 55B active sparse MoE, 64 layers, 1M context), built directly against upstream [`vllm-project/vllm#71117`](https://github.com/vllm-project/vllm/pull/71117) and [`beamivalice/sushi#280`](https://github.com/beamivalice/sushi/pull/280).

Designed so **day-0 community small quantizations** (`NVFP4`, `compressed-tensors` INT4/W4A16/FP8, `GPTQ-Marlin`, `AWQ-Marlin`, `--quantization online`, and `sushi` `STQ-1.75bpw` / `STQ-2.7bpw` packs) work out of the box — **even before training an adapter** via `ERGO_LOOP_DIR=zero`.

---

## Key Architectural Highlights

- **Grounded in Upstream `vllm/models/ergo/nvidia/` (`PR #71117`):**
  - Preserves `arch == "ErgoForCausalLM"` via a zero-import lazy `__getattr__` hook on `vllm.models.ergo` (zero CUDA/Triton imports and zero Hub calls in parent API processes), keeping `tokenizer_mode="ergo"`, `ErgoStrictThinkingLogitsProcessor`, the Rust `ergo` chat renderer, `--tool-call-parser ergo`, `--reasoning-parser ergo`, and `Amazon-FMR/Ergo-dspark` speculative decoding active without `--hf-overrides`.
  - Also registers `LoopedErgoForCausalLM` + `LoopedErgoForCausalLMConfig` in `MODELS_CONFIG_MAP` so explicit `--hf-overrides '{"architectures":["LoopedErgoForCausalLM"]}'` retains `tokenizer_mode="ergo"` and strict thinking.
- **Native FP32 Gated Residual Stream (`hc_mult = 1`, `hidden = 8192`):**
  - Operates directly on Ergo's native `float32` inter-layer residual stream and preserves `residual_norm`'s fused next-layer `attention_norm` across Prelude, `T` Core passes, `LoopCD-Hidden` (`arXiv:2610.02185`), and Coda (`0` ULP drift on `T=1`, `T>=2` zero-gate, `omega=0`, and non-thinking tokens).
- **3:1 Hybrid SWA-512 + Global NoPE KV Isolation:**
  - Allocates independent per-pass `Attention` modules (`...attn.pass{p}`) on **both** the `3/4` 512-token sliding-window RoPE layers (`(L+1) % 4 != 0`) and the `1/4` global causal NoPE layers (`(L+1) % 4 == 0`) inside the loop core, while keeping a single `ErgoMoE` instance per layer (`num_moe_layers == 63`, 0 GB duplicated trunk/expert weights, full EPLB + `TP` + `--enable-expert-parallel` + `@support_torch_compile` / CUDA Graphs).
- **Ergo-Native 5-Site LoRA Sharding (`TP = 1..16`):**
  - Supports fused `wqkv` (and split `wq`/`wk`/`wv`/`wkv` with GQA KV-head replication at `TP > 8`), `wo`, MoE `gate_kernel` router (sequence-parallel compatible), non-gated $\text{ReLU}^2$ shared expert (`shared_up_proj` + `shared_down_proj`), and optional Prelude/Coda dense `ErgoMLP` (`up` + `down`) with single-rounded rank-`r` FP32 TP all-reduce.
- **CUDA-Graph-Safe Live Controls (`LoopedErgoWorkerExtension`):**
  - Supports live `collective_rpc` inspection (`get_loop_status`), zero-graph-break `set_loop_cd_omega` / `set_loop_cd_thinking` via device buffers, and strictly in-place (`copy_from_()`) adapter hot-reload (`reload_loop_adapters`) preserving captured `data_ptr()` addresses.
- **Multi-Format Checkpoint Support:**
  - Loads `sushi-ergo-loop-v1` export directories, `kforge` (`exl3-mlx-ergo-loop-v1`) stem/separate directories, `loopedqwen`-style `ckpt_*.safetensors` (+ `CrossPassMixer` and `pass_delta`/`rem_delta`), Hugging Face `org/repo[:subpath]` specs, and synthetic `ERGO_LOOP_DIR=zero`.

---

## Repository Layout

- [`DESIGN.md`](DESIGN.md) — Detailed Ergo boundary math, hybrid KV cache physics, TP/EP sharding, online/small-quant lifecycle, and adversarial invariants
- [`CHANGELOG.md`](CHANGELOG.md) — Release history and adversarial review hardening log
- [`vllm_ergo_loop/`](vllm_ergo_loop/) — Standalone `vllm.general_plugins` Python package ([`README`](vllm_ergo_loop/README.md)) and 16-test parity/regression suite
- [`sushi_ergo_loop/`](sushi_ergo_loop/) — Complete Zig 0.16 `ergo_loop.zig`, `ergo_lora.zig`, and [`INTEGRATION.md`](sushi_ergo_loop/INTEGRATION.md) ready to drop into `beamivalice/sushi` `src/ergo/`
- [`tools/export_sushi_ergo.py`](tools/export_sushi_ergo.py) — Exports trained checkpoints (or `--init-zero` / `--init-random` bundles) to `sushi-ergo-loop-v1` with SHA-256 & tensor integrity verification
- [`tools/verify_vllm_ergo_loop.py`](tools/verify_vllm_ergo_loop.py) — Standalone CPU reference (`--mode cpu-ref`), tiny-vLLM CUDA (`--mode tiny-vllm`), and real small-quant Gate 0 (`--mode quant`) verifier
- [`tools/loop_v1_sushi_ergo.sh`](tools/loop_v1_sushi_ergo.sh) — `sushi` Gate V1 zero-KLD + prefix-cache warm-restore parity harness
- [`install_cuda.sh`](install_cuda.sh) / [`install_mac.sh`](install_mac.sh) — Turnkey CUDA (`vLLM`) and Apple Silicon (`sushi`) installers & launchers

---

## Quickstart When Small Quants Drop (CUDA `vLLM`)

```bash
# 1. Register plugin in your vLLM environment (e.g. vllm/vllm-openai:amazon-fmr-ergo or nightly):
NO_SERVE=1 ./install_cuda.sh

# 2. Run Gate 0 (T=1 == T=2 zero-gate greedy & logprob parity + tok/s benchmark) on the new quant:
python3 tools/verify_vllm_ergo_loop.py --mode quant --model <org/Ergo-Small-Quant> --tp 4

# 3. Launch OpenAI-compatible vLLM server (TP>1 automatically enables --enable-expert-parallel):
MODEL_REPO=<org/Ergo-Small-Quant> \
LOOP_CKPT=/path/to/adapter_or_zero \
LOOP_DEPTH=2 \
LOOP_CD_OMEGA=0.25 \
~/.local/bin/ergo-vllm-serve
```

## Quickstart on Apple Silicon (`sushi` STQ Packs, Once `sushi` Lands Ergo)

```bash
# Generates a pure-stdlib 8192-dim zero-gate identity adapter if LOOP_ADAPTER is omitted:
NO_SERVE=1 ./install_mac.sh

# Run Gate V1 (stock vs T=2 zero vs T=3 zero KLD == 0.0 + prefix-cache warm restore):
./tools/loop_v1_sushi_ergo.sh /path/to/sushi /path/to/Ergo-STQ-1.75bpw ~/.ergo-sushi/zero-adapter
```

## Local Verification (No GPU Required)

```bash
pytest -v vllm_ergo_loop/tests/test_ergo_loop_parity.py
python3 tools/verify_vllm_ergo_loop.py --mode cpu-ref
```
