# Changelog

## `v0.1.0` — Initial Release & Adversarial Hardening

### Zero-Fork `vLLM` Plugin (`vllm_ergo_loop`)
- **Upstream `Amazon-FMR/Ergo` (`vllm-project/vllm#71117`) Grounding:**
  - Single-stream FP32 residual (`hidden_size = 8192`, `hc_mult = 1`) and fused `residual_norm` boundary preservation across Prelude, `T` Core passes, `LoopCD-Hidden`, and Coda.
  - Isolated per-pass `Attention` modules (`...attn.pass{p}`) across **both** 512-token SWA RoPE layers (`3/4`) and global causal NoPE layers (`1/4`), while keeping one `ErgoMoE` per layer (`num_moe_layers == 63`, full EPLB + `TP` + `--enable-expert-parallel` compatibility).
  - `LoopedErgoForCausalLMConfig` registered in `MODELS_CONFIG_MAP` to preserve `tokenizer_mode = "ergo"` and `ErgoStrictThinkingLogitsProcessor` under explicit `LoopedErgoForCausalLM` overrides.
  - Lazy `__dict__`-safe `vllm.models.ergo` hook in `register()` (zero CUDA/Triton imports and zero Hub network calls in parent API processes; supports both `ERGO_LOOP_*` env vars and `config.json` / `--hf-overrides '{"looped_ergo": ...}'`).
- **Quantization, Compilation, & Live RPC Hardening:**
  - Streaming checkpoint fanout + `weight_loader` mirroring for `pass_attns` parameters (`k/v/q/prob_scale`) supporting `--quantization online` (`layerwise` `CopyCounter`), pre-quantized `MXFP4`/`MXFP8`/`NVFP4`/`compressed-tensors`/`Marlin`, and `--load-format dummy` via `_LoopPostLoadHook`.
  - `@support_torch_compile` with dynamic dims on `input_ids`, `positions`, `inputs_embeds`, and `thinking_mask`; pure-tensor `torch.cummax` `<think>...</think>` mask (`fullgraph=True` & CUDA-Graph safe, non-contiguous decode boundary resets, tensor `continuation_thinking`).
  - Outlier-channel-masked `LoopCD-Hidden` + exact `coda_in_curr` preservation on non-thinking tokens and `omega == 0`.
  - Atomic, topology-checked, strictly in-place (`copy_from_()`) adapter hot-reload (`reload_loop_adapters`) preserving CUDA-graphed `data_ptr()` addresses, plus `get_loop_status` worker RPC.
  - Strict checkpoint validation: HF repo-ID regex & path-traversal rejection, `control=True` + `depth > 1` refusal, square (`D == r`) layout-aware orientation, `pass_delta`/`rem_delta` + vector `g_base` folding, and unconsumed/`rexp_*` key rejection.

### `sushi` `--loop` Integration (`sushi_ergo_loop`, Zig 0.16)
- Complete `ergo_loop.zig` and `ergo_lora.zig` matching `beamivalice/sushi#280`:
  - Hybrid KV billing separating `extraLocalRings` (2 MiB/ring fixed SWA-512) from `extraGlobalLayers` (4 KiB/tok paged global NoPE, included in prefix-cache restore points).
  - Full `describe`, `load`, `parse`, `applyDir`, `checkAdapters`, `checkTrainerState`, `LoraDenseLayerMoeTarget` refusal on dense layer `0`, contiguous safetensors offset-tiling validation, overflow guards, and domain-separated `Export.digest`.
  - [`INTEGRATION.md`](sushi_ergo_loop/INTEGRATION.md) step-by-step wiring guide for `src/ergo/`.

### Tooling, Verification, & Turnkey Installers
- [`tools/export_sushi_ergo.py`](tools/export_sushi_ergo.py): Pass-shared stem validation, dense layer-0 refusal, `lora_round` preservation, exact FP32 `alpha / rank` verification, and full `adapter.safetensors` inspection.
- [`tools/verify_vllm_ergo_loop.py`](tools/verify_vllm_ergo_loop.py): Pure-PyTorch CPU Gate 0/Gate 1 verifier, live tiny-vLLM eager + compiled/CUDA-Graph verifier, and real small-quant Gate 0 verifier.
- [`tools/loop_v1_sushi_ergo.sh`](tools/loop_v1_sushi_ergo.sh): Trap-cleaned `sushi --serve` Gate V1 zero-KLD + prefix-cache warm-restore harness.
- [`install_cuda.sh`](install_cuda.sh) & [`install_mac.sh`](install_mac.sh): Power-of-two `TP` clamping, quoted-heredoc launcher generation, Ray env forwarding, `dspark`/`dflash` auto-detection, and zero-dependency pure-stdlib Mac identity adapter generation.
