"""Looped Amazon Ergo (`ErgoForCausalLM` / `LoopedErgoForCausalLM`) model execution for vLLM.

Grounded directly in upstream `vllm/models/ergo/nvidia/{model,attention,moe,norm}.py` (PR #71117):
  * Preserves Ergo's single-stream FP32 residual (`residual: [N, 8192] float32`) and fused
    sublayer boundary kernel (`residual_norm`) across Prelude, T Core passes, LoopCD-Hidden,
    and Coda.
  * Allocates isolated per-pass `Attention` instances (`prefix=f"...attn.pass{p}"`) on all
    core layers — covering both the 3/4 512-token sliding-window RoPE layers AND the 1/4
    global causal NoPE layers — while keeping a single `ErgoMoE` instance per layer so EPLB
    (`num_moe_layers == 63`), `TP + EP`, DeepGEMM MegaMoE, Marlin MXFP4/INT4, and
    `process_weights_after_loading()` work untouched with 0 GB of duplicated trunk/expert weights.
  * Preserves `EagleModelMixin` `aux_hidden_state_layers` semantics for `Ergo-dspark`
    speculative decoding (emitting core aux states once, on the final recurrent pass `T - 1`).
"""

from __future__ import annotations

from collections.abc import Iterable
import contextvars
import logging
import math
import re
from typing import Any, Callable, Optional, Union
import weakref

import torch
import torch.nn.functional as F
from torch import nn

from .config import ErgoLoopRuntimeConfig
from .math_ops import (
    CrossPassMixerWeights,
    LoopAdapterBundle,
    ShardedErgoLayerLoRA,
    WorkspaceEntryWeights,
    compute_thinking_token_mask,
    entry_apply,
    load_loop_bundle,
    loop_cd,
    lora_delta,
    mixer_apply,
)

logger = logging.getLogger("vllm_ergo_loop")

_PATCH_INSTALLED = False
_BUILT_CLASSES: Optional[tuple[type, type]] = None
_EXPLICIT_LOOP_ARCH_CTX: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "vllm_ergo_loop_explicit_arch", default=False
)
_ATTN_LEAF_RE = re.compile(r"^layers\.(\d+)\.attention\.attn\.(.+)$")


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x.float()).square().to(x.dtype)


def _tp_info() -> tuple[int, int]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()
    except Exception:
        return 0, 1


def _tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import tensor_model_parallel_all_reduce

    return tensor_model_parallel_all_reduce(x)


def _copy_attn_kv_scales(src_attn: nn.Module, dst_attn: nn.Module) -> None:
    """Mirror calibrated FP8/quantized KV & prob scales from pass-0 `Attention` onto `pass_attns`."""
    for attr in (
        "k_scale",
        "v_scale",
        "q_scale",
        "prob_scale",
        "_k_scale",
        "_v_scale",
        "_q_scale",
        "_prob_scale",
    ):
        s_val = getattr(src_attn, attr, None)
        d_val = getattr(dst_attn, attr, None)
        if isinstance(s_val, torch.Tensor) and isinstance(d_val, torch.Tensor):
            if not s_val.is_meta and not d_val.is_meta and d_val.shape == s_val.shape:
                d_val.data.copy_(s_val.data)
    for fattr in (
        "_k_scale_float",
        "_v_scale_float",
        "_q_scale_float",
        "_prob_scale_float",
    ):
        if hasattr(src_attn, fattr):
            setattr(dst_attn, fattr, getattr(src_attn, fattr))


class _LoopPostLoadHook(nn.Module):
    """Registered as the LAST child module on `LoopedErgoModel`.

    During vLLM's pre-order `model.named_modules()` walk in `process_weights_after_loading`,
    this hook runs strictly AFTER every `ErgoDecoderLayer`, `Attention`, and `ErgoMoE` has
    finalized its quantized weights/KV scales — covering normal loads, `--quantization online`,
    and `--load-format dummy` prior to `torch.compile` / CUDA Graph capture.
    """

    def __init__(self, owner: Any) -> None:
        super().__init__()
        self._owner_ref = weakref.ref(owner)

    def process_weights_after_loading(self) -> None:
        owner = self._owner_ref()
        if owner is not None:
            owner._on_post_weights_loaded()


def call_ergo_layer(
    layer: nn.Module,
    positions: torch.Tensor,
    residual: torch.Tensor,
    attention_input: torch.Tensor,
    next_norm: nn.Module,
    *,
    attn_pass_idx: int,
    lora: Optional[ShardedErgoLayerLoRA],
    residual_norm_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    qk_norm_rope_fn: Optional[Callable[..., tuple[torch.Tensor, torch.Tensor]]],
    tp_size: int = 1,
    tp_all_reduce_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    seq_parallel_chunk_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    tp_all_gather_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one `ErgoDecoderLayer` visit on pass `attn_pass_idx` with optional `lora`.

    When `attn_pass_idx == 0` and `lora is None`, delegates directly to `layer(...)`
    so stock pass-0 execution is 100% unmodified upstream code.
    """
    if attn_pass_idx == 0 and lora is None:
        return layer(positions, residual, attention_input, next_norm)

    # 1. Attention sublayer (using pass-0 `attn` or `pass_attns[attn_pass_idx - 1]`)
    attn = layer.attention
    has_attn_lora = lora is not None and (bool(lora.qkv_slices) or lora.wo is not None)
    if attn_pass_idx == 0 and not has_attn_lora:
        attn_branch = attn(positions, attention_input)
    else:
        qkv, _ = attn.wqkv(attention_input)
        if lora is not None and lora.qkv_slices:
            qkv = qkv.clone()
            for s, e, a_qkv, b_qkv, sc_qkv in lora.qkv_slices:
                qkv[..., s:e] = qkv[..., s:e] + lora_delta(
                    attention_input, a_qkv, b_qkv, sc_qkv, qkv.dtype
                )
        if attn.rotary_emb is None:
            q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
            q = attn._norm_heads(q, attn.q_norm)
            k = attn._norm_heads(k, attn.k_norm)
        else:
            if qk_norm_rope_fn is not None:
                q, k = qk_norm_rope_fn(
                    qkv.contiguous(),
                    positions,
                    attn.q_norm.weight,
                    attn.k_norm.weight,
                    attn.eps,
                    attn.rotary_emb.cos_sin_cache,
                    attn.wqkv.num_heads,
                    attn.wqkv.num_kv_heads,
                )
                v = qkv[:, attn.q_size + attn.kv_size :]
            else:
                # Pure-PyTorch fallback for unit/CPU mock environments without Triton op
                q, k, v = attn._fallback_qkv_rope(positions, qkv)

        kv_attn = attn.attn if attn_pass_idx == 0 else attn.pass_attns[attn_pass_idx - 1]
        attn_ctx = kv_attn(q, k, v)
        attn_branch, _ = attn.wo(attn_ctx)
        if lora is not None and lora.wo is not None:
            reduce_fn = (
                tp_all_reduce_fn
                if (tp_size > 1 and getattr(attn.wo, "reduce_results", True))
                else None
            )
            attn_branch = attn_branch + lora_delta(
                attn_ctx,
                lora.wo[0],
                lora.wo[1],
                lora.wo[2],
                attn_branch.dtype,
                tp_all_reduce_fn=reduce_fn,
            )

    residual, ffn_input = residual_norm_fn(
        attn_branch.contiguous(),
        residual.contiguous(),
        layer.post_attention_norm.weight,
        layer.post_attention_residual.branch_coefficient,
        layer.post_attention_residual.residual_coefficient,
        layer.ffn_norm.weight,
        layer.post_attention_norm.eps,
    )

    # 2. FFN sublayer (`ErgoMoE` on layers 1..63, `ErgoMLP` on dense layer 0)
    ffn = layer.feed_forward
    is_moe = hasattr(ffn, "experts") and hasattr(ffn, "shared_expert_output_norm")
    shared: Optional[torch.Tensor] = None
    shared_scale: Optional[torch.Tensor] = None

    if is_moe:
        has_moe_lora = lora is not None and (
            lora.router is not None
            or lora.shexp_up is not None
            or lora.shexp_down is not None
        )
        if not has_moe_lora:
            ffn_output, shared = ffn(ffn_input)
        else:
            if lora.shexp_up is None and lora.shexp_down is None:
                shared = ffn._shared_expert(ffn_input)
            else:
                up, _ = ffn.shared_up_proj(ffn_input)
                if lora.shexp_up is not None:
                    up = up + lora_delta(
                        ffn_input,
                        lora.shexp_up[0],
                        lora.shexp_up[1],
                        lora.shexp_up[2],
                        up.dtype,
                    )
                act = _relu2(up)
                shared, _ = ffn.shared_down_proj(act)
                if lora.shexp_down is not None:
                    reduce_fn = (
                        tp_all_reduce_fn
                        if (tp_size > 1 and getattr(ffn.shared_down_proj, "reduce_results", True))
                        else None
                    )
                    shared = shared + lora_delta(
                        act,
                        lora.shexp_down[0],
                        lora.shexp_down[1],
                        lora.shexp_down[2],
                        shared.dtype,
                        tp_all_reduce_fn=reduce_fn,
                    )

            num_tokens = ffn_input.shape[0]
            if getattr(ffn, "is_sequence_parallel", False) and seq_parallel_chunk_fn is not None:
                routed_input = seq_parallel_chunk_fn(ffn_input)
            else:
                routed_input = ffn_input
            if routed_input.is_cuda:
                router_logits = torch.mm(
                    routed_input, ffn.gate_kernel.t(), out_dtype=torch.float32
                )
            else:
                router_logits = torch.mm(
                    routed_input.float(), ffn.gate_kernel.float().t()
                )
            if lora.router is not None:
                router_logits = router_logits + lora_delta(
                    routed_input,
                    lora.router[0],
                    lora.router[1],
                    lora.router[2],
                    torch.float32,
                )
            ffn_output = ffn.experts(hidden_states=routed_input, router_logits=router_logits)
            if getattr(ffn, "is_sequence_parallel", False) and tp_all_gather_fn is not None:
                ffn_output = tp_all_gather_fn(ffn_output, 0)[:num_tokens]

        shared_scale = ffn.shared_expert_output_norm.scale
    else:
        has_mlp_lora = lora is not None and (
            lora.mlp_up is not None or lora.mlp_down is not None
        )
        if not has_mlp_lora:
            ffn_output = ffn(ffn_input)
        else:
            up, _ = ffn.up(ffn_input)
            if lora.mlp_up is not None:
                up = up + lora_delta(
                    ffn_input, lora.mlp_up[0], lora.mlp_up[1], lora.mlp_up[2], up.dtype
                )
            act = _relu2(up)
            ffn_output, _ = ffn.down(act)
            if lora.mlp_down is not None:
                reduce_fn = (
                    tp_all_reduce_fn
                    if (tp_size > 1 and getattr(ffn.down, "reduce_results", True))
                    else None
                )
                ffn_output = ffn_output + lora_delta(
                    act,
                    lora.mlp_down[0],
                    lora.mlp_down[1],
                    lora.mlp_down[2],
                    ffn_output.dtype,
                    tp_all_reduce_fn=reduce_fn,
                )

    return residual_norm_fn(
        ffn_output.contiguous(),
        residual.contiguous(),
        layer.post_ffn_norm.weight,
        layer.post_ffn_residual.branch_coefficient,
        layer.post_ffn_residual.residual_coefficient,
        next_norm.weight,
        layer.post_ffn_norm.eps,
        shared=None if shared is None else shared.contiguous(),
        shared_scale=shared_scale,
    )


def run_looped_ergo_forward(
    model: Any,
    *,
    input_ids: Optional[torch.Tensor],
    positions: torch.Tensor,
    inputs_embeds: Optional[torch.Tensor],
    cfg: ErgoLoopRuntimeConfig,
    bundle: LoopAdapterBundle,
    depth: int,
    device_entries: dict[int, WorkspaceEntryWeights],
    device_mixers: dict[int, dict[int, CrossPassMixerWeights]],
    device_core_loras: dict[int, dict[int, ShardedErgoLayerLoRA]],
    device_coda_loras: dict[int, ShardedErgoLayerLoRA],
    residual_norm_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    qk_norm_rope_fn: Optional[Callable[..., tuple[torch.Tensor, torch.Tensor]]],
    tp_size: int = 1,
    tp_all_reduce_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    seq_parallel_chunk_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    tp_all_gather_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    cd_omega_override: Optional[Union[torch.Tensor, float]] = None,
    continuation_thinking_override: Optional[Union[torch.Tensor, bool]] = None,
    thinking_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, list[torch.Tensor]]]:
    """Execute Prelude -> T Core passes -> optional LoopCD-Hidden -> Coda on `ErgoModel`.

    Separated from vLLM's `ErgoModel` class so the full recurrent loop, boundary
    `residual_norm` fusion, per-pass KV routing, and DSpark `aux_hidden_states`
    can be unit-tested deterministically without CUDA hardware.
    """
    if bundle.control and depth > 1:
        raise ValueError(
            f"Non-looped LoRA control adapter (control=True) cannot run with depth={depth} > 1"
        )
    if inputs_embeds is None:
        if input_ids is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided")
        inputs_embeds = model.embed_input_ids(input_ids)

    n_layers = len(model.layers)
    raw_aux = getattr(model, "aux_hidden_state_layers", ()) or ()
    aux_layers = set(raw_aux)
    for lid in aux_layers:
        if not (0 <= lid < n_layers):
            raise ValueError(
                f"aux_hidden_state_layers index {lid} out of range for {n_layers} layers"
            )

    residual = inputs_embeds.float()
    hidden_states = model.layers[0].attention_norm(residual).to(model.dtype)
    aux_hidden_states: list[torch.Tensor] = []

    # Stock fast path when T == 1 and not a control adapter
    if depth <= 1 and not bundle.control:
        for layer_id, layer in enumerate(model.layers):
            if layer_id in aux_layers:
                aux_hidden_states.append(residual.to(model.dtype))
            next_norm = (
                model.layers[layer_id + 1].attention_norm
                if layer_id + 1 < n_layers
                else model.norm
            )
            residual, hidden_states = layer(positions, residual, hidden_states, next_norm)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    cs = bundle.core_start
    ce = bundle.core_end
    if not (0 <= cs < ce <= n_layers):
        raise ValueError(
            f"Loop core [{cs}, {ce}) out of bounds for ErgoModel with {n_layers} layers"
        )

    def _step(
        lid: int,
        res: torch.Tensor,
        x_in: torch.Tensor,
        nxt_norm: nn.Module,
        p_idx: int,
        l_lora: Optional[ShardedErgoLayerLoRA],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return call_ergo_layer(
            model.layers[lid],
            positions,
            res,
            x_in,
            nxt_norm,
            attn_pass_idx=p_idx,
            lora=l_lora,
            residual_norm_fn=residual_norm_fn,
            qk_norm_rope_fn=qk_norm_rope_fn,
            tp_size=tp_size,
            tp_all_reduce_fn=tp_all_reduce_fn,
            seq_parallel_chunk_fn=seq_parallel_chunk_fn,
            tp_all_gather_fn=tp_all_gather_fn,
        )

    # 1. Prelude: layers [0, cs) — stock base, never adapted
    for lid in range(0, cs):
        if lid in aux_layers:
            aux_hidden_states.append(residual.to(model.dtype))
        next_norm = model.layers[lid + 1].attention_norm
        residual, hidden_states = _step(lid, residual, hidden_states, next_norm, 0, None)

    anchor_res = residual
    anchor_in = hidden_states

    # 2. Core passes p = 0 .. depth - 1 over layers [cs, ce)
    coda_first_norm = model.layers[ce].attention_norm if ce < n_layers else model.norm
    max_entry_slot = max(device_entries.keys()) if device_entries else 1
    max_mixer_slot = max(device_mixers.keys()) if device_mixers else 1
    max_core_slot = max(device_core_loras.keys()) if device_core_loras else 1

    s_first: Optional[torch.Tensor] = None
    s_prev: Optional[torch.Tensor] = None
    s_curr: Optional[torch.Tensor] = None
    coda_in_curr: Optional[torch.Tensor] = None

    for p in range(depth):
        s_before_pass = s_curr
        if p == 0:
            r = anchor_res
            x = anchor_in
        else:
            ew = device_entries[min(p, max_entry_slot)]
            if ew.is_zero:
                r = anchor_res
                x = anchor_in
            else:
                if s_curr is None:
                    raise RuntimeError("Internal loop invariant violated: s_curr is None on pass >= 1")
                r = entry_apply(
                    anchor_res,
                    s_curr,
                    ew.gs,
                    ew.gm,
                    ew.a,
                    ew.b,
                    norm_s_weight=ew.norm_s_weight,
                    norm_a_weight=ew.norm_a_weight,
                    norm_eps=ew.norm_eps,
                    zero_short_circuit=False,
                )
                # Preserve exact fused `anchor_in` even if an open adapter is hot-reloaded to zero gates
                gate_zero = ((ew.gs == 0).all() & (ew.gm == 0).all()).view(1, 1)
                x_recomp = model.layers[cs].attention_norm(r).to(model.dtype)
                x = torch.where(gate_zero, anchor_in, x_recomp)

        pass_mixers = (
            device_mixers.get(min(p, max_mixer_slot), {})
            if (p >= 1 and device_mixers)
            else {}
        )
        if p >= 1:
            pass_loras = device_core_loras.get(min(p, max_core_slot), {})
        elif bundle.control:
            pass_loras = (
                device_core_loras.get(min(device_core_loras.keys()), {})
                if device_core_loras
                else {}
            )
        else:
            pass_loras = {}

        for lid in range(cs, ce):
            mx = pass_mixers.get(lid)
            if mx is not None and not mx.is_zero and s_before_pass is not None:
                r = mixer_apply(
                    r,
                    s_before_pass,
                    mx.norm_weight,
                    mx.mix_a,
                    mx.mix_b,
                    mx.g_eff,
                    mx.dk_eff,
                    norm_eps=mx.norm_eps,
                    zero_short_circuit=False,
                )
                mx_zero = ((mx.g_eff == 0).all() & (mx.dk_eff == 0).all()).view(1, 1)
                x = torch.where(
                    mx_zero,
                    x,
                    model.layers[lid].attention_norm(r).to(model.dtype),
                )

            if p == depth - 1 and lid in aux_layers:
                aux_hidden_states.append(r.to(model.dtype))

            next_norm = (
                model.layers[lid + 1].attention_norm
                if (lid + 1 < ce)
                else coda_first_norm
            )
            r, x = _step(lid, r, x, next_norm, p, pass_loras.get(lid))

        if p == 0:
            s_first = r
        s_prev = s_curr
        s_curr = r
        coda_in_curr = x

    if s_curr is None or coda_in_curr is None:
        raise RuntimeError("Internal loop invariant violated: depth must be >= 1")

    # 3. Optional LoopCD-Hidden contrast before Coda
    omega_val: Union[torch.Tensor, float] = (
        cd_omega_override if cd_omega_override is not None else cfg.cd_omega
    )
    run_cd = depth >= 2 and (
        isinstance(omega_val, torch.Tensor) or float(omega_val) != 0.0
    )
    if run_cd:
        ref = s_first if cfg.cd_ref == "first" else s_prev
        if ref is None:
            raise RuntimeError("Internal loop invariant violated: LoopCD ref is None at depth >= 2")
        eff_mask = thinking_mask
        if (
            eff_mask is None
            and cfg.think_start_token_id is not None
            and cfg.think_end_token_id is not None
            and input_ids is not None
        ):
            cont_think: Union[torch.Tensor, bool] = (
                continuation_thinking_override
                if continuation_thinking_override is not None
                else cfg.cd_thinking
            )
            eff_mask = compute_thinking_token_mask(
                input_ids,
                cfg.think_start_token_id,
                cfg.think_end_token_id,
                positions=positions,
                continuation_thinking=cont_think,
            )
        r_coda = loop_cd(
            s_curr,
            ref,
            omega_val,
            rms_match_enabled=cfg.cd_rms_match,
            outlier_rms_thresh=cfg.cd_outlier_thresh,
            thinking_mask=eff_mask,
        )
        x_recomputed = coda_first_norm(r_coda).to(model.dtype)
        n_rows = r_coda.shape[0]
        if isinstance(omega_val, torch.Tensor):
            w_zero = (omega_val.to(device=r_coda.device) == 0.0)
            if w_zero.ndim == 0:
                w_zero = w_zero.view(1, 1)
            elif w_zero.ndim == 1:
                w_zero = w_zero.view(-1, 1)
        else:
            w_zero = torch.tensor(
                [[float(omega_val) == 0.0]],
                dtype=torch.bool,
                device=r_coda.device,
            )
        if eff_mask is not None:
            not_think = (~eff_mask.to(device=r_coda.device, dtype=torch.bool)).reshape(n_rows, 1)
            keep_coda_in = w_zero | not_think
        else:
            keep_coda_in = w_zero
        x_coda = torch.where(keep_coda_in, coda_in_curr, x_recomputed)
    else:
        r_coda, x_coda = s_curr, coda_in_curr

    # 4. Coda: layers [ce, n_layers), adapted when T > 1 or control=True
    coda_loras = device_coda_loras if (depth > 1 or bundle.control) else {}
    residual, hidden_states = r_coda, x_coda
    for lid in range(ce, n_layers):
        if lid in aux_layers:
            aux_hidden_states.append(residual.to(model.dtype))
        next_norm = (
            model.layers[lid + 1].attention_norm
            if lid + 1 < n_layers
            else model.norm
        )
        residual, hidden_states = _step(
            lid, residual, hidden_states, next_norm, 0, coda_loras.get(lid)
        )

    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states


def _register_core_pass_attentions(
    layer: nn.Module,
    *,
    config: Any,
    layer_id: int,
    cache_config: Any,
    quant_config: Any,
    num_passes: int,
    model_prefix: str = "model",
) -> None:
    """Allocate `pass_attns = nn.ModuleList([Attention(..., prefix=f'...pass{p}')])` on a core layer.

    Each `Attention` instance registers its own unique `layer_name` in
    `compilation_config.static_forward_context`, giving pass `p >= 1` isolated paged KV
    blocks on BOTH 512-token SWA layers (`(layer_id + 1) % 4 != 0`) and global causal
    NoPE layers (`(layer_id + 1) % 4 == 0`), compatible with V1 hybrid KV management,
    prefix caching, and CUDA Graphs.
    """
    from vllm.model_executor.layers.attention import Attention
    from vllm.models.ergo.nvidia.moe import non_expert_linear_quant_config

    attn = layer.attention
    if num_passes <= 1:
        attn.pass_attns = nn.ModuleList()
        return

    is_local = config.is_local_layer(layer_id)
    scale = config.head_dim**-0.5
    if not is_local and config.global_attention_scale is not None:
        scale *= config.global_attention_scale
    linear_quant_cfg = non_expert_linear_quant_config(quant_config)
    mpfx = model_prefix or "model"
    base_prefix = (
        getattr(attn.attn, "layer_name", None)
        or getattr(attn.attn, "prefix", None)
        or f"{mpfx}.layers.{layer_id}.attention.attn"
    )

    attn.pass_attns = nn.ModuleList(
        [
            Attention(
                attn.wqkv.num_heads,
                config.head_dim,
                scale,
                num_kv_heads=attn.wqkv.num_kv_heads,
                cache_config=cache_config,
                quant_config=linear_quant_cfg,
                per_layer_sliding_window=(
                    config.local_attention_window if is_local else None
                ),
                prefix=f"{base_prefix}.pass{p}",
            )
            for p in range(1, num_passes)
        ]
    )


def _compute_loop_topology_signature(
    *,
    depth: int,
    core_start: int,
    core_end: int,
    control: bool,
    entries: dict[int, WorkspaceEntryWeights],
    mixers: dict[int, dict[int, CrossPassMixerWeights]],
    core_loras: dict[int, dict[int, ShardedErgoLayerLoRA]],
    coda_loras: dict[int, ShardedErgoLayerLoRA],
) -> tuple[Any, ...]:
    return (
        depth,
        core_start,
        core_end,
        control,
        tuple((q, ew.is_zero, ew.topology_signature()) for q, ew in sorted(entries.items())),
        tuple(
            (
                q,
                tuple(
                    (lid, mx.is_zero, mx.topology_signature())
                    for lid, mx in sorted(mmap.items())
                ),
            )
            for q, mmap in sorted(mixers.items())
        ),
        tuple(
            (
                q,
                tuple(
                    (lid, ll.topology_signature())
                    for lid, ll in sorted(lmap.items())
                ),
            )
            for q, lmap in sorted(core_loras.items())
        ),
        tuple((lid, ll.topology_signature()) for lid, ll in sorted(coda_loras.items())),
    )


def build_ergo_loop_classes() -> tuple[type, type]:
    """Build `LoopedErgoModel` and `LoopedErgoForCausalLM` bound to upstream `vllm.models.ergo`."""
    global _BUILT_CLASSES
    if _BUILT_CLASSES is not None:
        return _BUILT_CLASSES

    from vllm.compilation.decorators import support_torch_compile
    from vllm.config import VllmConfig
    from vllm.distributed.communication_op import tensor_model_parallel_all_gather
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.model_executor.models.utils import sequence_parallel_chunk
    from vllm.models.ergo.nvidia import model as ergo_mod
    from vllm.models.ergo.nvidia.ops.attention import qk_norm_rope
    from vllm.models.ergo.nvidia.ops.norm import residual_norm
    from vllm.sequence import IntermediateTensors

    if not hasattr(ergo_mod, "_OrigErgoModel"):
        ergo_mod._OrigErgoModel = ergo_mod.ErgoModel  # type: ignore[attr-defined]
    if not hasattr(ergo_mod, "_OrigErgoForCausalLM"):
        ergo_mod._OrigErgoForCausalLM = ergo_mod.ErgoForCausalLM  # type: ignore[attr-defined]

    BaseErgoModel = ergo_mod._OrigErgoModel  # type: ignore[attr-defined]
    BaseErgoForCausalLM = ergo_mod._OrigErgoForCausalLM  # type: ignore[attr-defined]
    unwrapped_base_init = getattr(BaseErgoModel.__init__, "__wrapped__", BaseErgoModel.__init__)
    unwrapped_base_forward = getattr(BaseErgoModel.forward, "__wrapped__", BaseErgoModel.forward)

    @support_torch_compile(
        dynamic_arg_dims={
            "input_ids": 0,
            "positions": -1,
            "inputs_embeds": 0,
            "thinking_mask": 0,
        }
    )
    class LoopedErgoModel(BaseErgoModel):
        def __init__(
            self,
            *,
            vllm_config: VllmConfig,
            prefix: str = "",
            explicit_loop_arch: bool = False,
        ) -> None:
            # Invoke unwrapped ErgoModel.__init__ so TorchCompileWrapper runs ONCE after pass_attns exist
            unwrapped_base_init(self, vllm_config=vllm_config, prefix=prefix)
            is_explicit = bool(explicit_loop_arch or _EXPLICIT_LOOP_ARCH_CTX.get())
            hf_cfg = vllm_config.model_config.hf_config
            cfg = ErgoLoopRuntimeConfig.from_env_and_hf(
                hf_cfg,
                default_zero_if_explicit_arch=is_explicit,
            )
            self._ergo_loop_cfg: Optional[ErgoLoopRuntimeConfig] = cfg
            self._ergo_loop_bundle: Optional[LoopAdapterBundle] = None
            self._ergo_loop_depth: int = 1
            self._ergo_loop_entries: dict[int, WorkspaceEntryWeights] = {}
            self._ergo_loop_mixers: dict[int, dict[int, CrossPassMixerWeights]] = {}
            self._ergo_loop_core_loras: dict[int, dict[int, ShardedErgoLayerLoRA]] = {}
            self._ergo_loop_coda_loras: dict[int, ShardedErgoLayerLoRA] = {}
            self._ergo_loop_bound: bool = False
            self._ergo_loop_topology_frozen: bool = False

            if cfg is None:
                return

            if vllm_config.parallel_config.pipeline_parallel_size > 1:
                raise NotImplementedError(
                    "vllm_ergo_loop does not support pipeline_parallel_size > 1 "
                    "(use --tensor-parallel-size and --enable-expert-parallel)."
                )

            bundle = load_loop_bundle(
                cfg.loop_dir,
                zero=cfg.zero,
                target_depth=cfg.depth,
                hidden_size=int(self.config.hidden_size),
                num_layers=int(self.config.num_hidden_layers),
                num_dense_blocks=int(getattr(self.config, "num_dense_blocks", 1)),
                core_start_override=cfg.core_start,
                core_end_override=cfg.core_end,
                clamp_pass_idx=cfg.clamp_pass_idx,
            )
            if bundle.hidden_size != int(self.config.hidden_size):
                raise ValueError(
                    f"Adapter hidden_size={bundle.hidden_size} != ErgoConfig hidden_size={self.config.hidden_size}"
                )
            if bundle.hc_mult != 1:
                raise ValueError(
                    f"Ergo uses a single FP32 residual stream (hc_mult=1), got adapter hc_mult={bundle.hc_mult}"
                )
            if not (0 <= bundle.core_start < bundle.core_end <= len(self.layers)):
                raise ValueError(
                    f"Loop core [{bundle.core_start}, {bundle.core_end}) out of range for {len(self.layers)} layers"
                )

            depth = cfg.effective_depth(bundle.passes, bundle.control)
            if bundle.control and depth > 1:
                raise ValueError(
                    f"Non-looped LoRA control adapter (control=True) cannot run with depth={depth} > 1"
                )
            self._ergo_loop_bundle = bundle
            self._ergo_loop_depth = depth

            # CUDA-graph-safe buffers for live omega / thinking toggling
            self.register_buffer(
                "cd_omega_buf",
                torch.tensor([float(cfg.cd_omega)], dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "cd_thinking_buf",
                torch.tensor([1.0 if cfg.cd_thinking else 0.0], dtype=torch.float32),
                persistent=False,
            )

            if depth > 1:
                for lid in range(bundle.core_start, bundle.core_end):
                    _register_core_pass_attentions(
                        self.layers[lid],
                        config=self.config,
                        layer_id=lid,
                        cache_config=vllm_config.cache_config,
                        quant_config=vllm_config.quant_config,
                        num_passes=depth,
                        model_prefix=prefix or "model",
                    )

            # Register post-load hook LAST so it executes after all child layers/Attention finalize
            self._ergo_loop_post_load = _LoopPostLoadHook(self)

            n_local = sum(
                1
                for lid in range(bundle.core_start, bundle.core_end)
                if self.config.is_local_layer(lid)
            )
            n_global = (bundle.core_end - bundle.core_start) - n_local
            logger.info(
                "vllm_ergo_loop initialized: format=%s dir=%s depth=%d zero=%s "
                "core=[%d,%d) (%d SWA-%d + %d global NoPE) trained_passes=%d "
                "cd_omega=%.3f cd_ref=%s anchor_only=%s",
                bundle.format_name,
                cfg.loop_dir,
                depth,
                cfg.zero,
                bundle.core_start,
                bundle.core_end,
                n_local,
                int(self.config.local_attention_window),
                n_global,
                bundle.passes,
                cfg.cd_omega,
                cfg.cd_ref,
                cfg.anchor_only,
            )

        def _sync_pass_attn_kv_scales(self) -> None:
            if self._ergo_loop_bundle is None or self._ergo_loop_depth <= 1:
                return
            for lid in range(self._ergo_loop_bundle.core_start, self._ergo_loop_bundle.core_end):
                attn_mod = self.layers[lid].attention
                for pass_attn in getattr(attn_mod, "pass_attns", ()):
                    _copy_attn_kv_scales(attn_mod.attn, pass_attn)

        def _on_post_weights_loaded(self) -> None:
            self._sync_pass_attn_kv_scales()
            self.bind_loop_weights()

        def _materialize_control_buffers(self, device: torch.device) -> None:
            if self._ergo_loop_cfg is None:
                return
            if (
                not hasattr(self, "cd_omega_buf")
                or self.cd_omega_buf.is_meta
                or self.cd_omega_buf.device != device
            ):
                if self._ergo_loop_topology_frozen and not self.cd_omega_buf.is_meta:
                    raise RuntimeError(
                        f"Cannot move cd_omega_buf across devices ({self.cd_omega_buf.device} -> {device}) "
                        "after CUDA graph / compile topology is frozen"
                    )
                self.register_buffer(
                    "cd_omega_buf",
                    torch.tensor(
                        [float(self._ergo_loop_cfg.cd_omega)],
                        dtype=torch.float32,
                        device=device,
                    ),
                    persistent=False,
                )
            if (
                not hasattr(self, "cd_thinking_buf")
                or self.cd_thinking_buf.is_meta
                or self.cd_thinking_buf.device != device
            ):
                if self._ergo_loop_topology_frozen and not self.cd_thinking_buf.is_meta:
                    raise RuntimeError(
                        f"Cannot move cd_thinking_buf across devices ({self.cd_thinking_buf.device} -> {device}) "
                        "after CUDA graph / compile topology is frozen"
                    )
                self.register_buffer(
                    "cd_thinking_buf",
                    torch.tensor(
                        [1.0 if self._ergo_loop_cfg.cd_thinking else 0.0],
                        dtype=torch.float32,
                        device=device,
                    ),
                    persistent=False,
                )

        def _topology_signature(self) -> tuple[Any, ...]:
            if self._ergo_loop_bundle is None:
                return ()
            return _compute_loop_topology_signature(
                depth=self._ergo_loop_depth,
                core_start=self._ergo_loop_bundle.core_start,
                core_end=self._ergo_loop_bundle.core_end,
                control=self._ergo_loop_bundle.control,
                entries=self._ergo_loop_entries,
                mixers=self._ergo_loop_mixers,
                core_loras=self._ergo_loop_core_loras,
                coda_loras=self._ergo_loop_coda_loras,
            )

        @torch.no_grad()
        def bind_loop_weights(self, ckpt_override: Optional[str] = None) -> None:
            if self._ergo_loop_cfg is None or self._ergo_loop_bundle is None:
                return
            if self._ergo_loop_bound and ckpt_override is None:
                return

            cfg = self._ergo_loop_cfg
            cur_bundle = self._ergo_loop_bundle
            num_dense = int(getattr(self.config, "num_dense_blocks", 1))
            tp_rank, tp_size = _tp_info()
            device = self.layers[cur_bundle.core_start].attention_norm.weight.device
            if device.type == "meta":
                return

            if ckpt_override is not None:
                from .config import resolve_checkpoint_path

                resolved = resolve_checkpoint_path(ckpt_override)
                if not resolved:
                    raise ValueError(f"Invalid ckpt_override={ckpt_override!r}")
                is_zero_override = ckpt_override.strip().lower() == "zero"
                candidate_bundle = load_loop_bundle(
                    resolved,
                    zero=(is_zero_override or cfg.zero),
                    target_depth=self._ergo_loop_depth,
                    hidden_size=int(self.config.hidden_size),
                    num_layers=int(self.config.num_hidden_layers),
                    num_dense_blocks=num_dense,
                    core_start_override=(
                        cur_bundle.core_start if is_zero_override else None
                    ),
                    core_end_override=(
                        cur_bundle.core_end if is_zero_override else None
                    ),
                    clamp_pass_idx=cfg.clamp_pass_idx,
                )
                if candidate_bundle.hidden_size != int(self.config.hidden_size):
                    raise ValueError(
                        f"Hot-reloaded adapter hidden_size={candidate_bundle.hidden_size} != "
                        f"ErgoConfig hidden_size={self.config.hidden_size}"
                    )
                if candidate_bundle.hc_mult != 1:
                    raise ValueError(
                        f"Hot-reloaded adapter hc_mult={candidate_bundle.hc_mult} != 1"
                    )
                if (candidate_bundle.core_start, candidate_bundle.core_end) != (
                    cur_bundle.core_start,
                    cur_bundle.core_end,
                ):
                    raise ValueError(
                        f"Hot-reloaded adapter core [{candidate_bundle.core_start}, {candidate_bundle.core_end}) "
                        f"must match initialized core [{cur_bundle.core_start}, {cur_bundle.core_end})"
                    )
                if candidate_bundle.control != cur_bundle.control or (
                    candidate_bundle.control and self._ergo_loop_depth > 1
                ):
                    raise ValueError(
                        f"Hot-reloaded adapter control={candidate_bundle.control} incompatible "
                        f"with initialized control={cur_bundle.control}, depth={self._ergo_loop_depth}"
                    )
            else:
                candidate_bundle = cur_bundle

            def _shard_layer(
                lid: int,
                raw: Any,
                keep_zero_topology: bool = False,
            ) -> ShardedErgoLayerLoRA:
                layer = self.layers[lid]
                attn = layer.attention
                ffn = layer.feed_forward
                shexp_inter = (
                    int(ffn.shared_up_proj.output_size_per_partition)
                    if hasattr(ffn, "shared_up_proj")
                    else None
                )
                mlp_inter = (
                    int(ffn.up.output_size_per_partition)
                    if hasattr(ffn, "up")
                    else None
                )
                return ShardedErgoLayerLoRA(
                    raw,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    total_q_heads=int(self.config.num_attention_heads),
                    total_kv_heads=int(self.config.num_key_value_heads),
                    head_dim=int(self.config.head_dim),
                    local_q_size=int(attn.q_size),
                    local_kv_size=int(attn.kv_size),
                    wo_local_in=int(attn.wo.input_size_per_partition),
                    shexp_local_inter=shexp_inter,
                    mlp_local_inter=mlp_inter,
                    device=device,
                    is_moe_layer=(lid >= num_dense),
                    keep_zero_topology=keep_zero_topology,
                )

            # Stage all device tensors BEFORE mutating `self` so any validation error is atomic
            staged_entries: dict[int, WorkspaceEntryWeights] = {
                q: (ew.anchor_only() if cfg.anchor_only else ew).to(device)
                for q, ew in candidate_bundle.entries.items()
            }
            staged_mixers: dict[int, dict[int, CrossPassMixerWeights]] = {
                q: {lid: mx.to(device) for lid, mx in mmap.items()}
                for q, mmap in candidate_bundle.mixers_by_pass.items()
            }
            staged_core_loras: dict[int, dict[int, ShardedErgoLayerLoRA]] = {
                q: {
                    lid: _shard_layer(
                        lid,
                        raw,
                        keep_zero_topology=(
                            self._ergo_loop_bound
                            and q in self._ergo_loop_core_loras
                            and lid in self._ergo_loop_core_loras[q]
                            and self._ergo_loop_core_loras[q][lid].topology_signature()
                            != ((), None, None, None, None, None, None)
                        ),
                    )
                    for lid, raw in lmap.items()
                }
                for q, lmap in candidate_bundle.core_lora_by_pass.items()
            }
            staged_coda_loras: dict[int, ShardedErgoLayerLoRA] = {
                lid: _shard_layer(
                    lid,
                    raw,
                    keep_zero_topology=(
                        self._ergo_loop_bound
                        and lid in self._ergo_loop_coda_loras
                        and self._ergo_loop_coda_loras[lid].topology_signature()
                        != ((), None, None, None, None, None, None)
                    ),
                )
                for lid, raw in candidate_bundle.coda_lora.items()
            }

            if self._ergo_loop_bound:
                # Preserve `is_zero` flags from captured topology when already bound under frozen graphs
                if self._ergo_loop_topology_frozen:
                    for q, new_ew in staged_entries.items():
                        old_ew = self._ergo_loop_entries.get(q)
                        if old_ew is not None and not old_ew.is_zero:
                            new_ew.is_zero = False
                    for q, mmap in staged_mixers.items():
                        for lid, new_mx in mmap.items():
                            old_mx = self._ergo_loop_mixers.get(q, {}).get(lid)
                            if old_mx is not None and not old_mx.is_zero:
                                new_mx.is_zero = False

                new_sig = _compute_loop_topology_signature(
                    depth=self._ergo_loop_depth,
                    core_start=candidate_bundle.core_start,
                    core_end=candidate_bundle.core_end,
                    control=candidate_bundle.control,
                    entries=staged_entries,
                    mixers=staged_mixers,
                    core_loras=staged_core_loras,
                    coda_loras=staged_coda_loras,
                )
                old_sig = self._topology_signature()
                if new_sig == old_sig:
                    # Strictly in-place tensor copy — preserves every CUDA-Graph `data_ptr()`!
                    for q, dst_ew in self._ergo_loop_entries.items():
                        dst_ew.copy_from_(staged_entries[q])
                    for q, mmap in self._ergo_loop_mixers.items():
                        for lid, dst_mx in mmap.items():
                            dst_mx.copy_from_(staged_mixers[q][lid])
                    for q, lmap in self._ergo_loop_core_loras.items():
                        for lid, dst_ll in lmap.items():
                            dst_ll.copy_from_(staged_core_loras[q][lid])
                    for lid, dst_ll in self._ergo_loop_coda_loras.items():
                        dst_ll.copy_from_(staged_coda_loras[lid])
                    self._ergo_loop_bundle = candidate_bundle
                elif self._ergo_loop_topology_frozen:
                    raise ValueError(
                        "Hot-reloaded adapter topology (rank, active target sites, or gate structure) "
                        "differs from the already-compiled/CUDA-graphed loop topology; "
                        "restart vLLM with the new adapter or run with --enforce-eager."
                    )
                else:
                    self._ergo_loop_entries = staged_entries
                    self._ergo_loop_mixers = staged_mixers
                    self._ergo_loop_core_loras = staged_core_loras
                    self._ergo_loop_coda_loras = staged_coda_loras
                    self._ergo_loop_bundle = candidate_bundle
            else:
                self._materialize_control_buffers(device)
                self._sync_pass_attn_kv_scales()
                self._ergo_loop_entries = staged_entries
                self._ergo_loop_mixers = staged_mixers
                self._ergo_loop_core_loras = staged_core_loras
                self._ergo_loop_coda_loras = staged_coda_loras
                self._ergo_loop_bundle = candidate_bundle
                self._ergo_loop_bound = True

            msg = (
                f"vllm_ergo_loop: bound weights on tp_rank={tp_rank}/{tp_size} device={device} "
                f"(depth={self._ergo_loop_depth} format={self._ergo_loop_bundle.format_name} "
                f"entries={len(self._ergo_loop_entries)} coda={len(self._ergo_loop_coda_loras)} "
                f"cd_omega={float(self.cd_omega_buf.item()):.3f})"
            )
            logger.info("%s", msg)

        @torch.no_grad()
        def set_loop_cd_omega(self, omega: float) -> float:
            val = float(omega)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"omega must be finite and >= 0, got {omega!r}")
            if self._ergo_loop_cfg is not None:
                self._ergo_loop_cfg.cd_omega = val
            if hasattr(self, "cd_omega_buf") and not self.cd_omega_buf.is_meta:
                self.cd_omega_buf.fill_(val)
            return val

        @torch.no_grad()
        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            flag = bool(thinking)
            if self._ergo_loop_cfg is not None:
                self._ergo_loop_cfg.cd_thinking = flag
            if hasattr(self, "cd_thinking_buf") and not self.cd_thinking_buf.is_meta:
                self.cd_thinking_buf.fill_(1.0 if flag else 0.0)
            return flag

        def forward(
            self,
            input_ids: Optional[torch.Tensor],
            positions: torch.Tensor,
            inputs_embeds: Optional[torch.Tensor] = None,
            thinking_mask: Optional[torch.Tensor] = None,
        ) -> Union[torch.Tensor, tuple[torch.Tensor, list[torch.Tensor]]]:
            if self._ergo_loop_cfg is None or self._ergo_loop_bundle is None:
                return unwrapped_base_forward(self, input_ids, positions, inputs_embeds)
            if not self._ergo_loop_bound:
                self.bind_loop_weights()
            self._ergo_loop_topology_frozen = True

            _, tp_size = _tp_info()
            omega_eff = self.cd_omega_buf * self.cd_thinking_buf
            return run_looped_ergo_forward(
                self,
                input_ids=input_ids,
                positions=positions,
                inputs_embeds=inputs_embeds,
                cfg=self._ergo_loop_cfg,
                bundle=self._ergo_loop_bundle,
                depth=self._ergo_loop_depth,
                device_entries=self._ergo_loop_entries,
                device_mixers=self._ergo_loop_mixers,
                device_core_loras=self._ergo_loop_core_loras,
                device_coda_loras=self._ergo_loop_coda_loras,
                residual_norm_fn=residual_norm,
                qk_norm_rope_fn=qk_norm_rope,
                tp_size=tp_size,
                tp_all_reduce_fn=_tp_all_reduce,
                seq_parallel_chunk_fn=sequence_parallel_chunk,
                tp_all_gather_fn=tensor_model_parallel_all_gather,
                cd_omega_override=omega_eff,
                continuation_thinking_override=(self.cd_thinking_buf > 0.5),
                thinking_mask=thinking_mask,
            )

    class LoopedErgoForCausalLM(BaseErgoForCausalLM):
        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            archs = list(getattr(vllm_config.model_config.hf_config, "architectures", ()) or ())
            explicit_arch = "LoopedErgoForCausalLM" in archs
            tok = _EXPLICIT_LOOP_ARCH_CTX.set(explicit_arch)
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                _EXPLICIT_LOOP_ARCH_CTX.reset(tok)

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            if not isinstance(self.model, LoopedErgoModel) or self.model._ergo_loop_depth <= 1:
                loaded = super().load_weights(weights)
                if isinstance(self.model, LoopedErgoModel):
                    self.model.bind_loop_weights()
                return loaded

            all_params = dict(self.named_parameters())

            def _fanout_pass_attn_weights() -> Iterable[tuple[str, torch.Tensor]]:
                for ckpt_name, tensor in weights:
                    yield ckpt_name, tensor
                    m = _ATTN_LEAF_RE.fullmatch(ckpt_name)
                    if m is not None:
                        lid_s, leaf = m.group(1), m.group(2)
                        lid_i = int(lid_s)
                        pass_attns = getattr(
                            self.model.layers[lid_i].attention, "pass_attns", ()
                        )
                        for p_idx in range(len(pass_attns)):
                            dup_ckpt = f"layers.{lid_s}.attention.pass_attns.{p_idx}.{leaf}"
                            if f"model.{dup_ckpt}" in all_params:
                                yield dup_ckpt, tensor

            loaded = super().load_weights(_fanout_pass_attn_weights())

            # Mirror any remaining non-meta parameters on `pass_attns` through `weight_loader`
            bundle = self.model._ergo_loop_bundle
            if bundle is not None:
                for lid in range(bundle.core_start, bundle.core_end):
                    attn_mod = self.model.layers[lid].attention
                    src_params = dict(attn_mod.attn.named_parameters())
                    for p_idx, pass_attn in enumerate(getattr(attn_mod, "pass_attns", ())):
                        for pname, dst_param in pass_attn.named_parameters():
                            full_dst = f"model.layers.{lid}.attention.pass_attns.{p_idx}.{pname}"
                            if full_dst not in loaded:
                                src_param = src_params.get(pname)
                                if (
                                    src_param is not None
                                    and not src_param.is_meta
                                    and not dst_param.is_meta
                                ):
                                    loader = getattr(
                                        dst_param, "weight_loader", default_weight_loader
                                    )
                                    loader(dst_param, src_param.data)
                                loaded.add(full_dst)

            self.model._sync_pass_attn_kv_scales()
            self.model.bind_loop_weights()
            return loaded

        def forward(
            self,
            input_ids: Optional[torch.Tensor],
            positions: torch.Tensor,
            intermediate_tensors: Optional[IntermediateTensors] = None,
            inputs_embeds: Optional[torch.Tensor] = None,
            thinking_mask: Optional[torch.Tensor] = None,
        ) -> Union[torch.Tensor, tuple[torch.Tensor, list[torch.Tensor]]]:
            if isinstance(self.model, LoopedErgoModel):
                return self.model(input_ids, positions, inputs_embeds, thinking_mask)
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)

        def reload_loop_adapters(self, ckpt_path: str) -> str:
            if not isinstance(self.model, LoopedErgoModel):
                raise RuntimeError("Ergo model was not initialized with LoopedErgoModel")
            self.model.bind_loop_weights(ckpt_override=ckpt_path)
            return ckpt_path

        def set_loop_cd_omega(self, omega: float) -> float:
            if not isinstance(self.model, LoopedErgoModel):
                raise RuntimeError("Ergo model was not initialized with LoopedErgoModel")
            return self.model.set_loop_cd_omega(omega)

        def set_loop_cd_thinking(self, thinking: bool) -> bool:
            if not isinstance(self.model, LoopedErgoModel):
                raise RuntimeError("Ergo model was not initialized with LoopedErgoModel")
            return self.model.set_loop_cd_thinking(thinking)

    # Ensure `ergo_mod.ErgoModel` resolves to `LoopedErgoModel` inside `BaseErgoForCausalLM.__init__`
    # without per-instance global mutation (`LoopedErgoModel` is a strict no-op when unconfigured).
    ergo_mod.ErgoModel = LoopedErgoModel  # type: ignore[assignment]
    _BUILT_CLASSES = (LoopedErgoModel, LoopedErgoForCausalLM)
    return _BUILT_CLASSES


def install_ergo_patch() -> None:
    """Upgrade `vllm.models.ergo.nvidia.model.ErgoForCausalLM` in-place when active."""
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from vllm.models.ergo.nvidia import model as ergo_mod

    loop_model_cls, loop_causal_cls = build_ergo_loop_classes()
    ergo_mod.ErgoModel = loop_model_cls  # type: ignore[assignment]
    ergo_mod.ErgoForCausalLM = loop_causal_cls  # type: ignore[assignment]
    _PATCH_INSTALLED = True


def __getattr__(name: str) -> Any:
    if name in ("LoopedErgoModel", "LoopedErgoForCausalLM"):
        m_cls, c_cls = build_ergo_loop_classes()
        globals()["LoopedErgoModel"] = m_cls
        globals()["LoopedErgoForCausalLM"] = c_cls
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
