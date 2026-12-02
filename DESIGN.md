# Looped Amazon Ergo (`vllm_ergo_loop` + `sushi-ergo-loop-v1`) — Architecture & Invariants

## 1. Goal & Scope
Provide zero-fork **vLLM** (`vllm.general_plugins`) and **Sushi** (`--loop`) recurrent-depth + `LoopCD-Hidden` inference support for **`Amazon-FMR/Ergo`** (`ErgoForCausalLM`, 1.1T total / 55B active MoE, 64 layers, 1M context) ahead of community small quantizations (`NVFP4`, INT4/W4A16/FP8 `compressed-tensors`, `GPTQ/AWQ-Marlin`, `--quantization online`, and Sushi `STQ-1.75bpw` / `STQ-2.7bpw` packs).

Supports all four operational evaluation arms — including day-0 smoke and throughput testing on any small quant **before an adapter is trained** via `ERGO_LOOP_DIR=zero`:
1. **Stock (`ERGO_LOOP_DEPTH=1`, `control=False`)**: Bitwise-identical upstream `ErgoForCausalLM` (`0` extra kernels, `0` extra KV caches).
2. **Zero-Gate Identity (`ERGO_LOOP_DEPTH>=2`, `ERGO_LOOP_ZERO=1` or `ERGO_LOOP_DIR=zero`)**: Runs `T >= 2` passes over core layers with isolated per-pass KV caches and zeroed gates/LoRA-B; matches `T=1` **bit-for-bit** (Gate 0 verification).
3. **Looped (`ERGO_LOOP_DEPTH=2..8`, `ERGO_LOOP_CD_OMEGA=0`)**: `Prelude -> Pass 0 (stock) -> Pass 1..T-1 (WorkspaceEntry + optional CrossPassMixer + Core LoRA + isolated per-pass KV caches) -> Coda (Coda LoRA)`.
4. **Looped + `LoopCD-Hidden` (`ERGO_LOOP_DEPTH>=2`, `ERGO_LOOP_CD_OMEGA>0`)**: Applies RMS-ratio-preserving `LoopCD-Hidden` (`arXiv:2610.02185`) in FP32 on the post-core residual stream (`s_{T-1}` vs `s_{T-2}` or `s_0`) right before Coda, with optional `<think>...</think>` token gating and massive-outlier channel protection.

---

## 2. Grounding in Upstream `vllm/models/ergo` (PR `#71117`) & `Amazon-FMR/Ergo`

### 2.1 Exact Base Model Geometry (`config.json`)
| Field | Value | Loop Implication |
|---|---|---|
| `architectures` / `model_type` | `["ErgoForCausalLM"]` / `"ergo"` | Keep `arch == "ErgoForCausalLM"` intact via a zero-import lazy `__getattr__` hook on `vllm.models.ergo` (`__dict__`-level check so parent API processes never import CUDA/Triton). Also register `LoopedErgoForCausalLM` + `LoopedErgoForCausalLMConfig` in `MODELS_CONFIG_MAP` so explicit `--hf-overrides` retains `tokenizer_mode = "ergo"` and `ErgoStrictThinkingLogitsProcessor`. |
| `num_hidden_layers` / `num_dense_blocks` | `64` (`L0` dense ReLU² `32768`, `L1..63` MoE) | `core_start >= num_dense_blocks` (`1`) keeps `L0` in Prelude; default loop core is `[32, 48)` (four 4-layer hybrid superblocks), Coda `[48, 64)`. |
| `hidden_size` / residual stream | `8192`, single-stream (`hc_mult = 1`), **`torch.float32`** | Unlike BF16-residual models or 4-stream HC models (`dsv41`, `qwen4_exp`), Ergo's inter-layer `residual` is natively `fp32 [N, 8192]`. `WorkspaceEntry` and `LoopCD-Hidden` operate directly in `fp32` with zero inter-pass BF16 quantization loss. |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | `64` Q / `8` KV (`8:1` GQA), `head_dim = 128`, `rms_norm_eps = 1e-12` | `TP` must divide `64` (`1, 2, 4, 8, 16, 32, 64`). At `TP <= 8`, KV heads shard `8 // tp_size` per rank; at `TP > 8`, KV heads replicate (`tp_rank // (tp_size // 8)`). `wqkv` LoRA sharding handles both regimes identically to `QKVParallelLinear`. |
| `global_attention_every_n_layers` / `local_attention_window` | Every 4th layer (`(L+1) % 4 == 0`: `L3, 7, ..., 63`) is global causal **NoPE**; the other 3/4 (`(L+1) % 4 != 0`) are **512-token SWA** + interleaved FP32 RoPE | **Every core layer** owns a KV-writing `Attention` module (3 SWA-512 layers + 1 Global-NoPE layer per 4-layer group). Every extra pass `p >= 1` allocates its own `Attention(prefix=f"{attn.layer_name}.pass{p}")` so pass `p >= 1` never overwrites pass `0`'s SWA or Global KV cache. |
| `ErgoMoE` (`L1..63`) | `256` routed ReLU² experts (`top-8`, sigmoid `gate_kernel [256, 8192]` + `router_bias`), per-expert output RMSNorm before sum, + 1 **non-gated ReLU²** shared expert (`shared_up_proj [8192->8192]`, `shared_down_proj [8192->8192]`, `shared_expert_output_norm`) | Shared expert has **2** projections (`shared_up_proj`, `shared_down_proj`), not 3 SwiGLU matrices. Router `gate_kernel` is a raw `nn.Parameter` (`torch.mm`), hooked directly in FP32 before `ffn.experts(...)`. Note: `ErgoMoE` requires `--enable-expert-parallel` whenever `TP > 1`. |
| `ErgoForCausalLM` EPLB | `moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]` | **Never duplicate `ErgoMoE` instances across passes** — doing so would alter `num_moe_layers` (`63`) and break EPLB & Marlin/DeepGEMM `process_weights_after_loading`. Instead, keep one `ErgoDecoderLayer` per backbone layer and attach `pass_attns = nn.ModuleList(...)` inside `ErgoAttention`. |

---

## 3. Ergo Boundary Mechanics (`residual_norm` Fusion & Zero-ULP Guards)

In upstream `vllm/models/ergo/nvidia/model.py`, `ErgoDecoderLayer.forward(positions, residual, attention_input, next_norm)` fuses the end of layer `L`'s FFN (`shared` norm+add, `post_ffn_norm`, gated residual mix `branch_coef * branch + residual_coef * residual -> residual_out`) with the **next** layer's input norm (`(residual_out * rstd * next_norm.weight).to(dtype) -> next_input`):

1. **Prelude Exit (`L = core_start - 1`)**:
   - `next_norm = layers[core_start].attention_norm`.
   - Produces `(anchor_res [fp32], anchor_in [bf16])`.
2. **Core Pass `p = 0`**:
   - Enters `layers[core_start]` with `(anchor_res, anchor_in)`, stock `attn` (`pass_idx = 0`), no LoRA (unless `control=True` with `depth == 1`).
   - On `L = core_end - 1`, `next_norm = coda_first_norm` (`layers[core_end].attention_norm` if `core_end < 64` else `self.norm`), producing `(s_0, coda_in_0)`.
   - When `T == 1` and `not control`, execution runs the stock `for layer in model.layers:` fast path with **zero extra kernel calls**.
3. **Core Pass `p >= 1`**:
   - `ew = entry_for_pass(p)`:
     - If `ew.is_zero`: `r = anchor_res`, `x = anchor_in` (zero-op bitwise short-circuit).
     - Else: `r = entry_apply(anchor_res, s_{p-1})` (`fp32`), and `x = torch.where((gs==0)&(gm==0), anchor_in, layers[core_start].attention_norm(r).to(dtype))` (preserving exact fused `anchor_in` even if an open adapter is hot-reloaded to zero gates under CUDA Graphs).
   - Runs `L = core_start .. core_end - 1` using `pass_attns[p - 1]` and `core_lora` (plus optional `CrossPassMixer` before each core layer).
   - Produces `(s_p, coda_in_p)`.
4. **`LoopCD-Hidden` -> Coda Entry (`L = core_end`)**:
   - Computes pure-tensor `<think>...</think>` mask via `torch.cummax` (`compute_thinking_token_mask`, `torch.compile(fullgraph=True)` & CUDA-Graph safe, resetting at `positions == 0`, non-contiguous `positions[t] != positions[t-1] + 1`, and `query_start_loc` boundaries).
   - When `outlier_rms_thresh > 0`, massive-outlier channels (`|s_{T-1}| > thresh * rms(s_{T-1})`) receive zero contrast delta and are excluded from the RMS-match ratio so normal channels are never shrunk.
   - Reuses fused `coda_in_{T-1}` via `torch.where(w_zero | ~eff_mask, coda_in_{T-1}, coda_first_norm(r_coda))` so `omega == 0` and non-thinking tokens incur **0 BF16 ULP** re-normalization drift.
5. **`Ergo-dspark` (`EagleModelMixin` `aux_hidden_state_layers`)**:
   - Default Eagle3/DSpark target layers on 64-layer Ergo are `(2, 32, 61)` (`prelude`, `core`, `coda`).
   - `LoopedErgoModel` emits `aux_hidden_states` once per requested `layer_id`: during Prelude for `layer_id < core_start`, on the **final core pass `p == T - 1`** for `core_start <= layer_id < core_end`, and after `LoopCD-Hidden` during Coda for `layer_id >= core_end`.

---

## 4. Quantization, `torch.compile` / CUDA Graphs, & Hot-Reload Lifecycle

- **Small Quants & `--quantization online` & `--load-format dummy` Ready**:
  - Base `wqkv`, `wo`, `shared_up_proj`, `shared_down_proj`, and `experts` are never duplicated, unwrapped, or dequantized.
  - `LoopedErgoForCausalLM.load_weights` fans out checkpoint `layers.{L}.attention.attn.*` scale tensors directly to `pass_attns.*` in layer order and routes any remaining `pass_attns` parameters through `weight_loader` so `layerwise.py` `CopyCounter` (`--quantization online`) counts 100% of layer elements.
  - `_LoopPostLoadHook` is registered as the **final** submodule on `LoopedErgoModel` so `process_weights_after_loading()` mirrors finalized `_k_scale`/`_v_scale`/`_q_scale`/`_prob_scale` floats/buffers and binds loop weights *after* all child `Attention`/`ErgoMoE` modules finish — including under `--load-format dummy` and meta-tensor initialization.
- **`torch.compile` & CUDA-Graph-Safe Hot-Reload**:
  - `LoopedErgoModel` is decorated with `@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1, "inputs_embeds": 0, "thinking_mask": 0})` and calls unwrapped `BaseErgoModel.__init__` so compilation wrapping runs once *after* `pass_attns` register in `static_forward_context`.
  - `bind_loop_weights(ckpt_override=...)` stages and validates the candidate bundle atomically before touching model state, verifies `_topology_signature()` once `_ergo_loop_topology_frozen` is set, and copies all `WorkspaceEntry`, `CrossPassMixer`, and `ShardedErgoLayerLoRA` tensors (with `lora_scale` folded into `B`) **strictly in-place** via `.copy_from_()`, keeping every CUDA-graphed `data_ptr()` valid.
  - Note on routed-expert LoRA (`rexp_up` / `rexp_down`): `vllm_ergo_loop` targets the 5 shared/dense sites (`wqkv`, `wo`, `router`, `shexp_up`, `shexp_down`, plus dense `mlp_up`/`mlp_down`) so fused Marlin/DeepGEMM 256-expert kernels run at 100% peak speed; checkpoints containing `rexp_*` or unrecognized LoRA keys fail fast with `ValueError`.

---

## 5. Sushi Integration (`sushi-ergo-loop-v1`, Zig 0.16)

Located in [`sushi_ergo_loop/`](sushi_ergo_loop/) and [`tools/export_sushi_ergo.py`](tools/export_sushi_ergo.py):
- **Complete Drop-In Zig 0.16 Modules (`ergo_loop.zig`, `ergo_lora.zig`)**:
  - Full API parity with `dsv41_loop.zig` and `dsv41_lora.zig`: `describe`, `load`, `parse`, `applyDir`, `checkAdapters`, `checkTrainerState`, `residentBytes`, `isZero`, `hasRouted`, contiguous safetensors offset-tiling validation, `LoraDenseLayerMoeTarget` refusal on dense layer `0`, overflow-checked dimensions, and domain-separated `Export.digest`.
- **Hybrid SWA-512 + Global-NoPE KV Billing**:
  - Unlike DeepSeek-V4.1 (where core layers only owned 128-token SWA rings), Ergo's core contains both **local SWA-512 layers** (`(L+1) % 4 != 0`) and **global NoPE layers** (`(L+1) % 4 == 0`).
  - `ergo_loop.zig` computes both `extraLocalRings` (billed in `stateFixedBytes`: `512 * 2 * 8 * 128 * 2B = 2 MiB` per local core pass visit) and `extraGlobalLayers` (billed in `stateBytesPerToken`: `4,096 B/tok` per global core pass visit, e.g. `16 KiB/tok` for `[32, 48)` at `T=2`, and included in prefix-cache restore points).
