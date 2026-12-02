"""Exact FP32 recurrent entry, LoopCD-Hidden, TP/EP LoRA sharding, and multi-format
checkpoint loading for Looped Amazon Ergo (`ErgoForCausalLM`).

Supported adapter formats:
  1. `sushi-ergo-loop-v1` export directory (`loop.json`, `entry.safetensors`, `core/`, `coda/`)
  2. `exl3-mlx-ergo-loop-v1` trainer checkpoint (`loop_config.json` + `loop.safetensors`,
     both `stem` and `separate` LoRA modes)
  3. `loopedqwen`-style single-file checkpoint (`ckpt_*.safetensors` + optional `.json`,
     including learned `WorkspaceEntry` norms, `CrossPassMixer`, and `pass_delta`/`rem_delta` gates)
  4. `"zero"` in-memory synthetic identity bundle for day-0 small-quant verification before
     any loop adapter is trained.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Optional, Union

import torch
from safetensors.torch import load_file as load_safetensors

from .config import default_core_span_for_layers

ENTRY_EPS: float = 1e-6

SUSHI_ERGO_LOOP_FORMAT = "sushi-ergo-loop-v1"
TRAINER_ERGO_LOOP_FORMATS = frozenset({
    "exl3-mlx-ergo-loop-v1",
    "exl3-mlx-dsv41-loop-v1",
})
ACCEPTED_SUSHI_LOOP_FORMATS = frozenset({
    SUSHI_ERGO_LOOP_FORMAT,
    "sushi-dsv41-loop-v1",
})


def _rms(x: torch.Tensor, eps: float = ENTRY_EPS) -> torch.Tensor:
    """RMS along last dimension in fp32."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


def _align_gate(gate: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast `[D]` or `[1, D]` or `[hc, D]` gate cleanly against `[N, D]` or `[N, hc, D]`."""
    if ref.ndim == 2:
        if gate.ndim == 2 and gate.shape[0] == 1:
            return gate.squeeze(0)
        return gate
    if gate.ndim == 1:
        return gate.unsqueeze(0)
    return gate


def entry_apply(
    anchor: torch.Tensor,
    s: torch.Tensor,
    gs: torch.Tensor,
    gm: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    norm_s_weight: Optional[torch.Tensor] = None,
    norm_a_weight: Optional[torch.Tensor] = None,
    norm_eps: float = ENTRY_EPS,
    zero_short_circuit: bool = False,
) -> torch.Tensor:
    """WorkspaceEntry on Ergo's single-stream FP32 residual `[N, D]` (or `[N, hc, D]`)."""
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim not in (2, 3):
        raise ValueError(f"expected 2D [N, D] or 3D [N, hc, D], got {anchor.shape}")
    if zero_short_circuit and torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0:
        return anchor

    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    ns = sf / _rms(sf, eps=norm_eps)
    na = af / _rms(af, eps=norm_eps)
    if norm_s_weight is not None:
        ns = ns * _align_gate(norm_s_weight, af)
    if norm_a_weight is not None:
        na = na * _align_gate(norm_a_weight, af)

    s_hat = ns * (_rms(af, eps=ENTRY_EPS) / _rms(ns, eps=ENTRY_EPS))
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, a), b)

    gs_aligned = _align_gate(gs, af)
    gm_aligned = _align_gate(gm, af)
    out = af + torch.tanh(gs_aligned) * (s_hat - af) + gm_aligned * delta
    return out.to(anchor.dtype)


def mixer_apply(
    x: torch.Tensor,
    m_prev: torch.Tensor,
    norm_weight: torch.Tensor,
    mix_a: torch.Tensor,
    mix_b: torch.Tensor,
    g_eff: torch.Tensor,
    dk_eff: torch.Tensor,
    *,
    norm_eps: float = 1e-5,
    zero_short_circuit: bool = False,
) -> torch.Tensor:
    """Optional `CrossPassMixer` (`loopedqwen` layout) applied to `x` before a core layer."""
    if x.shape != m_prev.shape:
        raise ValueError(f"x shape {x.shape} != m_prev shape {m_prev.shape}")
    if zero_short_circuit and torch.count_nonzero(g_eff) == 0 and torch.count_nonzero(dk_eff) == 0:
        return x
    xf = x.to(torch.float32)
    mf = m_prev.to(torch.float32)
    u = (mf / _rms(mf, eps=norm_eps)) * _align_gate(norm_weight, xf)
    delta = torch.matmul(torch.matmul(u, mix_a), mix_b)
    out = xf + _align_gate(dk_eff, xf) * xf + _align_gate(g_eff, xf) * delta
    return out.to(x.dtype)


def loop_cd(
    final: torch.Tensor,
    ref: torch.Tensor,
    omega: Union[float, torch.Tensor],
    *,
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 0.0,
    thinking_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """LoopCD-Hidden (`arXiv:2610.02185`), supporting Python float and CUDA-graph buffer `omega`.

    * When `omega == 0` (float or zero tensor buffer) or `thinking_mask == False`, preserves
      `final` bit-for-bit (`0` ULP drift).
    * When `outlier_rms_thresh > 0`, massive-outlier channels (`|mf| > thresh * rms(mf)`) have
      zero extrapolation delta AND are excluded from the RMS-match ratio so normal channels
      are never shrunk by amplified outliers (matching `loopedqwen/loop_guards.py`).
    """
    if isinstance(omega, (int, float)) and float(omega) == 0.0:
        return final
    if final.shape != ref.shape:
        raise ValueError(f"final shape {final.shape} != ref shape {ref.shape}")

    mf = final.to(torch.float32)
    rf = ref.to(torch.float32)

    if isinstance(omega, torch.Tensor):
        w: Union[float, torch.Tensor] = omega.to(device=mf.device, dtype=torch.float32)
        while isinstance(w, torch.Tensor) and w.ndim < mf.ndim:
            w = w.unsqueeze(-1)
    else:
        w = float(omega)

    if thinking_mask is not None:
        tmask = thinking_mask.to(device=mf.device, dtype=torch.float32)
        while tmask.ndim < mf.ndim:
            tmask = tmask.unsqueeze(-1)
        w = w * tmask

    delta = mf - rf
    if outlier_rms_thresh > 0.0:
        tok_rms = _rms(mf, eps=ENTRY_EPS)
        keep = mf.abs() <= (float(outlier_rms_thresh) * tok_rms)
        keep_f = keep.to(torch.float32)
        pushed = mf + w * torch.where(keep, delta, torch.zeros_like(delta))
        if rms_match_enabled:
            denom = keep_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            ref_rms = torch.sqrt((mf.square() * keep_f).sum(dim=-1, keepdim=True) / denom + ENTRY_EPS)
            src_rms = torch.sqrt((pushed.square() * keep_f).sum(dim=-1, keepdim=True) / denom + ENTRY_EPS)
            scaled = torch.where(keep, pushed * (ref_rms / src_rms), mf)
        else:
            scaled = torch.where(keep, pushed, mf)
    else:
        pushed = mf + w * delta
        if rms_match_enabled:
            scaled = pushed * (_rms(mf, eps=ENTRY_EPS) / _rms(pushed, eps=ENTRY_EPS))
        else:
            scaled = pushed

    if isinstance(w, torch.Tensor):
        scaled = torch.where(w == 0.0, mf, scaled)

    return scaled.to(final.dtype)


def compute_thinking_token_mask(
    input_ids: torch.Tensor,
    think_start_id: int,
    think_end_id: int,
    *,
    positions: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    default_thinking: Union[bool, torch.Tensor] = False,
    continuation_thinking: Union[bool, torch.Tensor] = False,
    include_end_token: bool = False,
) -> torch.Tensor:
    """Pure-tensor (`torch.compile` & CUDA Graph safe) `<think>...</think>` mask.

    * Zero `.cpu()`, `.tolist()`, or `.item()` host syncs.
    * Resets state at every packed-batch sequence boundary (`positions == 0`, non-contiguous
      `positions[t] != positions[t - 1] + 1`, or `query_start_loc` boundaries).
    * Tagless continuation segments starting at `positions > 0` (e.g. 1-token decode steps)
      default to `continuation_thinking` (accepts Python `bool` or 0D/1D bool/float Tensor).
    """
    ids = input_ids.reshape(-1)
    n = ids.shape[0]
    dev = ids.device
    if n == 0:
        return torch.zeros(0, dtype=torch.bool, device=dev)

    idx = torch.arange(n, device=dev, dtype=torch.int64)
    seg_start_mask = torch.zeros(n, device=dev, dtype=torch.bool)
    seg_start_mask[0] = True

    pos_flat: Optional[torch.Tensor] = None
    if positions is not None:
        pos_flat = positions.reshape(-1).to(device=dev, dtype=torch.int64)
        if pos_flat.shape[0] >= n:
            pos_flat = pos_flat[:n]
            seg_start_mask = seg_start_mask | (pos_flat == 0)
            if n > 1:
                # Any jump != +1 (decode batch, prefix-cached continuation, or new request) starts a segment
                non_contig = pos_flat[1:] != (pos_flat[:-1] + 1)
                seg_start_mask[1:] = seg_start_mask[1:] | non_contig
        else:
            pos_flat = None

    if query_start_loc is not None:
        qsl = query_start_loc.reshape(-1).to(device=dev, dtype=torch.int64)
        valid_qsl = qsl[(qsl >= 0) & (qsl < n)]
        seg_start_mask.scatter_(0, valid_qsl, True)

    seg_start_idx = torch.cummax(torch.where(seg_start_mask, idx, -1), dim=0)[0]

    is_start = ids == int(think_start_id)
    is_end = ids == int(think_end_id)
    last_start = torch.cummax(torch.where(is_start, idx, -1), dim=0)[0]
    last_end = torch.cummax(torch.where(is_end, idx, -1), dim=0)[0]

    # Ignore tags belonging to earlier packed segments
    last_start = torch.where(last_start >= seg_start_idx, last_start, -1)
    last_end = torch.where(last_end >= seg_start_idx, last_end, -1)

    has_start = last_start >= 0
    has_end = last_end >= 0

    cont_bool = (
        (continuation_thinking.to(device=dev) != 0).reshape(())
        if isinstance(continuation_thinking, torch.Tensor)
        else torch.tensor(bool(continuation_thinking), device=dev, dtype=torch.bool)
    )
    def_bool = (
        (default_thinking.to(device=dev) != 0).reshape(())
        if isinstance(default_thinking, torch.Tensor)
        else torch.tensor(bool(default_thinking), device=dev, dtype=torch.bool)
    )

    if pos_flat is not None:
        seg_first_pos = pos_flat.gather(0, seg_start_idx.clamp_min(0))
        no_tag_default = torch.where(seg_first_pos > 0, cont_bool, def_bool)
    else:
        no_tag_default = def_bool.expand(n)

    active = torch.where(
        has_start & has_end,
        last_start > last_end,
        torch.where(
            has_start,
            torch.ones(n, device=dev, dtype=torch.bool),
            torch.where(
                has_end,
                torch.zeros(n, device=dev, dtype=torch.bool),
                no_tag_default,
            ),
        ),
    )
    if include_end_token:
        active = active | is_end
    else:
        active = active & (~is_end)
    return active.reshape(input_ids.shape)


def lora_delta(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    out_dtype: torch.dtype,
    *,
    tp_all_reduce_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """Compute `(scale * ((x_f32 @ a) @ b)).to(out_dtype)` in FP32."""
    mid = torch.matmul(x.to(torch.float32), a)
    if tp_all_reduce_fn is not None:
        mid = tp_all_reduce_fn(mid)
    z = torch.matmul(mid, b)
    return (z * float(scale)).to(out_dtype)


def pad_and_slice_column(
    b: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    """Zero-pad `b: [r, out_total]` to `tp_size * partition_size` then slice rank's shard."""
    total_padded = tp_size * partition_size
    if b.shape[1] > total_padded:
        raise ValueError(
            f"column LoRA B out_dim={b.shape[1]} exceeds tp_size*partition_size={total_padded}"
        )
    if b.shape[1] < total_padded:
        pad = b.new_zeros((b.shape[0], total_padded - b.shape[1]))
        b = torch.cat((b, pad), dim=1)
    start = tp_rank * partition_size
    return b[:, start : start + partition_size].contiguous()


def pad_and_slice_row(
    a: torch.Tensor,
    tp_rank: int,
    tp_size: int,
    partition_size: int,
) -> torch.Tensor:
    """Zero-pad `a: [in_total, r]` to `tp_size * partition_size` then slice rank's shard."""
    total_padded = tp_size * partition_size
    if a.shape[0] > total_padded:
        raise ValueError(
            f"row LoRA A in_dim={a.shape[0]} exceeds tp_size*partition_size={total_padded}"
        )
    if a.shape[0] < total_padded:
        pad = a.new_zeros((total_padded - a.shape[0], a.shape[1]))
        a = torch.cat((a, pad), dim=0)
    start = tp_rank * partition_size
    return a[start : start + partition_size].contiguous()


def shard_ergo_qkv_lora(
    *,
    wqkv: Optional[tuple[torch.Tensor, torch.Tensor, float]],
    wq: Optional[tuple[torch.Tensor, torch.Tensor, float]],
    wk: Optional[tuple[torch.Tensor, torch.Tensor, float]],
    wv: Optional[tuple[torch.Tensor, torch.Tensor, float]],
    wkv: Optional[tuple[torch.Tensor, torch.Tensor, float]],
    tp_rank: int,
    tp_size: int,
    total_q_heads: int,
    total_kv_heads: int,
    head_dim: int,
    local_q_size: int,
    local_kv_size: int,
) -> list[tuple[int, int, torch.Tensor, torch.Tensor, float]]:
    """Slice any combination of fused `wqkv`, split `wq`/`wk`/`wv`, or `wkv` LoRAs into
    rank-local `(start, end, A, B_local, scale)` slices matching `QKVParallelLinear` layout
    `[Q_local | K_local | V_local]`, including GQA KV-head replication when `tp_size > total_kv_heads`.
    """
    total_q_size = total_q_heads * head_dim
    total_kv_size = total_kv_heads * head_dim
    expected_local_qkv = local_q_size + 2 * local_kv_size

    if total_q_heads % tp_size != 0:
        raise ValueError(f"total_q_heads={total_q_heads} not divisible by tp_size={tp_size}")
    q_start = tp_rank * local_q_size
    if q_start + local_q_size > total_q_size:
        raise ValueError(
            f"q_start + local_q_size ({q_start + local_q_size}) exceeds total_q_size ({total_q_size})"
        )
    if tp_size <= total_kv_heads:
        if total_kv_heads % tp_size != 0:
            raise ValueError(f"total_kv_heads={total_kv_heads} not divisible by tp_size={tp_size}")
        kv_rank = tp_rank
    else:
        if tp_size % total_kv_heads != 0:
            raise ValueError(f"tp_size={tp_size} not divisible by total_kv_heads={total_kv_heads}")
        replicas = tp_size // total_kv_heads
        kv_rank = tp_rank // replicas
    kv_start = kv_rank * local_kv_size
    if kv_start + local_kv_size > total_kv_size:
        raise ValueError(
            f"kv_start + local_kv_size ({kv_start + local_kv_size}) exceeds total_kv_size ({total_kv_size})"
        )

    out: list[tuple[int, int, torch.Tensor, torch.Tensor, float]] = []

    if wqkv is not None:
        a, b, sc = wqkv
        want_total = total_q_size + 2 * total_kv_size
        if b.shape[1] != want_total:
            raise ValueError(f"wqkv LoRA B out_dim={b.shape[1]} != expected {want_total}")
        bq = b[:, :total_q_size][:, q_start : q_start + local_q_size]
        bk = b[:, total_q_size : total_q_size + total_kv_size][:, kv_start : kv_start + local_kv_size]
        bv = b[:, total_q_size + total_kv_size :][:, kv_start : kv_start + local_kv_size]
        b_local = torch.cat((bq, bk, bv), dim=1).contiguous()
        if b_local.shape[1] != expected_local_qkv:
            raise ValueError(
                f"wqkv local shard width {b_local.shape[1]} != expected {expected_local_qkv}"
            )
        out.append((0, expected_local_qkv, a, b_local, sc))

    if wq is not None:
        a, b, sc = wq
        if b.shape[1] != total_q_size:
            raise ValueError(f"wq LoRA B out_dim={b.shape[1]} != expected {total_q_size}")
        out.append((0, local_q_size, a, b[:, q_start : q_start + local_q_size].contiguous(), sc))

    if wk is not None:
        a, b, sc = wk
        if b.shape[1] != total_kv_size:
            raise ValueError(f"wk LoRA B out_dim={b.shape[1]} != expected {total_kv_size}")
        out.append((
            local_q_size,
            local_q_size + local_kv_size,
            a,
            b[:, kv_start : kv_start + local_kv_size].contiguous(),
            sc,
        ))

    if wv is not None:
        a, b, sc = wv
        if b.shape[1] != total_kv_size:
            raise ValueError(f"wv LoRA B out_dim={b.shape[1]} != expected {total_kv_size}")
        out.append((
            local_q_size + local_kv_size,
            expected_local_qkv,
            a,
            b[:, kv_start : kv_start + local_kv_size].contiguous(),
            sc,
        ))

    if wkv is not None:
        a, b, sc = wkv
        if b.shape[1] != 2 * total_kv_size:
            raise ValueError(f"wkv LoRA B out_dim={b.shape[1]} != expected {2 * total_kv_size}")
        bk = b[:, :total_kv_size][:, kv_start : kv_start + local_kv_size]
        bv = b[:, total_kv_size:][:, kv_start : kv_start + local_kv_size]
        out.append((
            local_q_size,
            expected_local_qkv,
            a,
            torch.cat((bk, bv), dim=1).contiguous(),
            sc,
        ))

    return out


@dataclass
class WorkspaceEntryWeights:
    gs: torch.Tensor
    gm: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    is_zero: bool
    norm_s_weight: Optional[torch.Tensor] = None
    norm_a_weight: Optional[torch.Tensor] = None
    norm_eps: float = ENTRY_EPS

    def to(self, device: torch.device) -> WorkspaceEntryWeights:
        return WorkspaceEntryWeights(
            gs=self.gs.to(device=device, dtype=torch.float32).contiguous(),
            gm=self.gm.to(device=device, dtype=torch.float32).contiguous(),
            a=self.a.to(device=device, dtype=torch.float32).contiguous(),
            b=self.b.to(device=device, dtype=torch.float32).contiguous(),
            is_zero=self.is_zero,
            norm_s_weight=(
                None
                if self.norm_s_weight is None
                else self.norm_s_weight.to(device=device, dtype=torch.float32).contiguous()
            ),
            norm_a_weight=(
                None
                if self.norm_a_weight is None
                else self.norm_a_weight.to(device=device, dtype=torch.float32).contiguous()
            ),
            norm_eps=self.norm_eps,
        )

    def anchor_only(self) -> WorkspaceEntryWeights:
        """Exact match to `exl3_mlx.loop.anchor_only_loop`: zero `gs` and state-reading `a[:D]`."""
        d = self.gs.shape[-1]
        a_anc = self.a.clone()
        a_anc[:d, :].zero_()
        gs_zero = torch.zeros_like(self.gs)
        is_zero = bool(torch.count_nonzero(self.gm) == 0)
        return WorkspaceEntryWeights(
            gs=gs_zero,
            gm=self.gm.clone(),
            a=a_anc,
            b=self.b.clone(),
            is_zero=is_zero,
            norm_s_weight=None if self.norm_s_weight is None else self.norm_s_weight.clone(),
            norm_a_weight=None if self.norm_a_weight is None else self.norm_a_weight.clone(),
            norm_eps=self.norm_eps,
        )

    def zeroed(self) -> WorkspaceEntryWeights:
        return WorkspaceEntryWeights(
            gs=torch.zeros_like(self.gs),
            gm=torch.zeros_like(self.gm),
            a=self.a.clone(),
            b=self.b.clone(),
            is_zero=True,
            norm_s_weight=None if self.norm_s_weight is None else self.norm_s_weight.clone(),
            norm_a_weight=None if self.norm_a_weight is None else self.norm_a_weight.clone(),
            norm_eps=self.norm_eps,
        )

    def topology_signature(self) -> tuple[Any, ...]:
        return (
            bool(self.is_zero),
            tuple(self.gs.shape),
            tuple(self.gm.shape),
            tuple(self.a.shape),
            tuple(self.b.shape),
            None if self.norm_s_weight is None else tuple(self.norm_s_weight.shape),
            None if self.norm_a_weight is None else tuple(self.norm_a_weight.shape),
            float(self.norm_eps),
        )

    @torch.no_grad()
    def copy_from_(self, src: WorkspaceEntryWeights) -> None:
        """Update tensors strictly in-place to preserve CUDA-graph `data_ptr()`s."""
        if self.topology_signature() != src.topology_signature():
            raise RuntimeError(
                f"WorkspaceEntry topology mismatch during hot-reload: "
                f"{self.topology_signature()} vs {src.topology_signature()}"
            )
        self.gs.copy_(src.gs)
        self.gm.copy_(src.gm)
        self.a.copy_(src.a)
        self.b.copy_(src.b)
        if self.norm_s_weight is not None and src.norm_s_weight is not None:
            self.norm_s_weight.copy_(src.norm_s_weight)
        if self.norm_a_weight is not None and src.norm_a_weight is not None:
            self.norm_a_weight.copy_(src.norm_a_weight)


@dataclass
class CrossPassMixerWeights:
    norm_weight: torch.Tensor
    mix_a: torch.Tensor
    mix_b: torch.Tensor
    g_eff: torch.Tensor
    dk_eff: torch.Tensor
    is_zero: bool
    norm_eps: float = 1e-5

    def to(self, device: torch.device) -> CrossPassMixerWeights:
        return CrossPassMixerWeights(
            norm_weight=self.norm_weight.to(device=device, dtype=torch.float32).contiguous(),
            mix_a=self.mix_a.to(device=device, dtype=torch.float32).contiguous(),
            mix_b=self.mix_b.to(device=device, dtype=torch.float32).contiguous(),
            g_eff=self.g_eff.to(device=device, dtype=torch.float32).contiguous(),
            dk_eff=self.dk_eff.to(device=device, dtype=torch.float32).contiguous(),
            is_zero=self.is_zero,
            norm_eps=self.norm_eps,
        )

    def zeroed(self) -> CrossPassMixerWeights:
        return CrossPassMixerWeights(
            norm_weight=self.norm_weight.clone(),
            mix_a=self.mix_a.clone(),
            mix_b=self.mix_b.clone(),
            g_eff=torch.zeros_like(self.g_eff),
            dk_eff=torch.zeros_like(self.dk_eff),
            is_zero=True,
            norm_eps=self.norm_eps,
        )

    def topology_signature(self) -> tuple[Any, ...]:
        return (
            bool(self.is_zero),
            tuple(self.norm_weight.shape),
            tuple(self.mix_a.shape),
            tuple(self.mix_b.shape),
            tuple(self.g_eff.shape),
            tuple(self.dk_eff.shape),
            float(self.norm_eps),
        )

    @torch.no_grad()
    def copy_from_(self, src: CrossPassMixerWeights) -> None:
        if self.topology_signature() != src.topology_signature():
            raise RuntimeError(
                f"CrossPassMixer topology mismatch during hot-reload: "
                f"{self.topology_signature()} vs {src.topology_signature()}"
            )
        self.norm_weight.copy_(src.norm_weight)
        self.mix_a.copy_(src.mix_a)
        self.mix_b.copy_(src.mix_b)
        self.g_eff.copy_(src.g_eff)
        self.dk_eff.copy_(src.dk_eff)


LoRAPairWithScale = tuple[torch.Tensor, torch.Tensor, float]


@dataclass
class ErgoLayerLoRA:
    """Logical (unsharded) LoRA pairs `(A [in, r], B [r, out], scale)` for one Ergo layer."""

    wqkv: Optional[LoRAPairWithScale] = None
    wq: Optional[LoRAPairWithScale] = None
    wk: Optional[LoRAPairWithScale] = None
    wv: Optional[LoRAPairWithScale] = None
    wkv: Optional[LoRAPairWithScale] = None
    wo: Optional[LoRAPairWithScale] = None
    router: Optional[LoRAPairWithScale] = None
    shexp_up: Optional[LoRAPairWithScale] = None
    shexp_down: Optional[LoRAPairWithScale] = None
    mlp_up: Optional[LoRAPairWithScale] = None
    mlp_down: Optional[LoRAPairWithScale] = None

    def is_empty(self) -> bool:
        return all(
            getattr(self, f) is None
            for f in (
                "wqkv",
                "wq",
                "wk",
                "wv",
                "wkv",
                "wo",
                "router",
                "shexp_up",
                "shexp_down",
                "mlp_up",
                "mlp_down",
            )
        )

    def zeroed(self) -> ErgoLayerLoRA:
        def zp(p: Optional[LoRAPairWithScale]) -> Optional[LoRAPairWithScale]:
            if p is None:
                return None
            return (p[0].clone(), torch.zeros_like(p[1]), p[2])

        return ErgoLayerLoRA(
            wqkv=zp(self.wqkv),
            wq=zp(self.wq),
            wk=zp(self.wk),
            wv=zp(self.wv),
            wkv=zp(self.wkv),
            wo=zp(self.wo),
            router=zp(self.router),
            shexp_up=zp(self.shexp_up),
            shexp_down=zp(self.shexp_down),
            mlp_up=zp(self.mlp_up),
            mlp_down=zp(self.mlp_down),
        )


class ShardedErgoLayerLoRA:
    """TP-sharded, device-resident FP32 LoRA tensors for one Ergo layer on one pass."""

    def __init__(
        self,
        raw: ErgoLayerLoRA,
        *,
        tp_rank: int,
        tp_size: int,
        total_q_heads: int,
        total_kv_heads: int,
        head_dim: int,
        local_q_size: int,
        local_kv_size: int,
        wo_local_in: int,
        shexp_local_inter: Optional[int],
        mlp_local_inter: Optional[int],
        device: torch.device,
        is_moe_layer: bool = True,
        keep_zero_topology: bool = False,
    ) -> None:
        def mv(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, dtype=torch.float32).contiguous()

        def is_pair_active(a: torch.Tensor, b: torch.Tensor, sc: float) -> bool:
            if keep_zero_topology:
                return True
            return float(sc) != 0.0 and bool(torch.count_nonzero(b) > 0 and torch.count_nonzero(a) > 0)

        raw_qkv = shard_ergo_qkv_lora(
            wqkv=raw.wqkv,
            wq=raw.wq,
            wk=raw.wk,
            wv=raw.wv,
            wkv=raw.wkv,
            tp_rank=tp_rank,
            tp_size=tp_size,
            total_q_heads=total_q_heads,
            total_kv_heads=total_kv_heads,
            head_dim=head_dim,
            local_q_size=local_q_size,
            local_kv_size=local_kv_size,
        )
        # Fold `sc` into `B` as a 0-D buffer or directly into `B` so hot-reload `.copy_()` updates scale too!
        self.qkv_slices: list[tuple[int, int, torch.Tensor, torch.Tensor, float]] = [
            (s, e, mv(a), mv(b * float(sc)), 1.0)
            for s, e, a, b, sc in raw_qkv
            if is_pair_active(a, b, sc)
        ]

        if raw.wo is not None and is_pair_active(*raw.wo):
            a_wo = pad_and_slice_row(raw.wo[0], tp_rank, tp_size, wo_local_in)
            self.wo: Optional[LoRAPairWithScale] = (
                mv(a_wo),
                mv(raw.wo[1] * float(raw.wo[2])),
                1.0,
            )
        else:
            self.wo = None

        if raw.router is not None and not is_moe_layer:
            raise RuntimeError(
                "Adapter contains MoE router LoRA (`gate_kernel`), but target layer is a dense ErgoMLP."
            )
        if raw.router is not None and is_pair_active(*raw.router):
            self.router: Optional[LoRAPairWithScale] = (
                mv(raw.router[0]),
                mv(raw.router[1] * float(raw.router[2])),
                1.0,
            )
        else:
            self.router = None

        self.shexp_up: Optional[LoRAPairWithScale] = None
        self.shexp_down: Optional[LoRAPairWithScale] = None
        if (raw.shexp_up is not None or raw.shexp_down is not None) and shexp_local_inter is None:
            raise RuntimeError(
                "Adapter contains shared-expert LoRA weights (shexp_up/shexp_down), "
                "but layer does not have ErgoMoE shared_up_proj/shared_down_proj."
            )
        if shexp_local_inter is not None:
            if raw.shexp_up is not None and is_pair_active(*raw.shexp_up):
                b_up = pad_and_slice_column(raw.shexp_up[1], tp_rank, tp_size, shexp_local_inter)
                self.shexp_up = (mv(raw.shexp_up[0]), mv(b_up * float(raw.shexp_up[2])), 1.0)
            if raw.shexp_down is not None and is_pair_active(*raw.shexp_down):
                a_dn = pad_and_slice_row(raw.shexp_down[0], tp_rank, tp_size, shexp_local_inter)
                self.shexp_down = (mv(a_dn), mv(raw.shexp_down[1] * float(raw.shexp_down[2])), 1.0)

        self.mlp_up: Optional[LoRAPairWithScale] = None
        self.mlp_down: Optional[LoRAPairWithScale] = None
        if (raw.mlp_up is not None or raw.mlp_down is not None) and mlp_local_inter is None:
            raise RuntimeError(
                "Adapter contains dense MLP LoRA weights (mlp_up/mlp_down) on an MoE layer."
            )
        if mlp_local_inter is not None:
            if raw.mlp_up is not None and is_pair_active(*raw.mlp_up):
                b_mup = pad_and_slice_column(raw.mlp_up[1], tp_rank, tp_size, mlp_local_inter)
                self.mlp_up = (mv(raw.mlp_up[0]), mv(b_mup * float(raw.mlp_up[2])), 1.0)
            if raw.mlp_down is not None and is_pair_active(*raw.mlp_down):
                a_mdn = pad_and_slice_row(raw.mlp_down[0], tp_rank, tp_size, mlp_local_inter)
                self.mlp_down = (mv(a_mdn), mv(raw.mlp_down[1] * float(raw.mlp_down[2])), 1.0)

    def topology_signature(self) -> tuple[Any, ...]:
        def _psig(p: Optional[LoRAPairWithScale]) -> Any:
            return None if p is None else (tuple(p[0].shape), tuple(p[1].shape))

        return (
            tuple((s, e, tuple(a.shape), tuple(b.shape)) for s, e, a, b, _ in self.qkv_slices),
            _psig(self.wo),
            _psig(self.router),
            _psig(self.shexp_up),
            _psig(self.shexp_down),
            _psig(self.mlp_up),
            _psig(self.mlp_down),
        )

    @torch.no_grad()
    def copy_from_(self, src: ShardedErgoLayerLoRA) -> None:
        if self.topology_signature() != src.topology_signature():
            raise RuntimeError(
                f"ShardedErgoLayerLoRA topology mismatch during hot-reload: "
                f"{self.topology_signature()} vs {src.topology_signature()}"
            )
        for (_, _, a_dst, b_dst, _), (_, _, a_src, b_src, _) in zip(self.qkv_slices, src.qkv_slices):
            a_dst.copy_(a_src)
            b_dst.copy_(b_src)
        for attr in ("wo", "router", "shexp_up", "shexp_down", "mlp_up", "mlp_down"):
            p_dst = getattr(self, attr)
            p_src = getattr(src, attr)
            if p_dst is not None and p_src is not None:
                p_dst[0].copy_(p_src[0])
                p_dst[1].copy_(p_src[1])


@dataclass
class LoopAdapterBundle:
    format_name: str
    core_start: int
    core_end: int
    passes: int
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, WorkspaceEntryWeights]
    core_lora_by_pass: dict[int, dict[int, ErgoLayerLoRA]]
    coda_lora: dict[int, ErgoLayerLoRA]
    mixers_by_pass: dict[int, dict[int, CrossPassMixerWeights]] = field(default_factory=dict)
    lora_round: str = "trainer"
    clamp_pass_slot: Optional[int] = None

    def _eff_slot(self, pass_idx: int, max_key: int) -> int:
        cap = max_key
        if self.clamp_pass_slot is not None:
            cap = min(cap, max(1, int(self.clamp_pass_slot) + 1))
        return min(pass_idx, cap)

    def entry_for_pass(self, pass_idx: int) -> WorkspaceEntryWeights:
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        slot = self._eff_slot(pass_idx, max(self.entries.keys()))
        return self.entries[slot]

    def core_lora_for_pass(self, pass_idx: int) -> dict[int, ErgoLayerLoRA]:
        if not self.core_lora_by_pass:
            return {}
        if pass_idx <= 0:
            return self.core_lora_by_pass[min(self.core_lora_by_pass.keys())]
        slot = self._eff_slot(pass_idx, max(self.core_lora_by_pass.keys()))
        return self.core_lora_by_pass.get(slot, {})

    def mixers_for_pass(self, pass_idx: int) -> dict[int, CrossPassMixerWeights]:
        if not self.mixers_by_pass or pass_idx < 1:
            return {}
        slot = self._eff_slot(pass_idx, max(self.mixers_by_pass.keys()))
        return self.mixers_by_pass.get(slot, {})

    def zeroed(self) -> LoopAdapterBundle:
        return LoopAdapterBundle(
            format_name=self.format_name,
            core_start=self.core_start,
            core_end=self.core_end,
            passes=self.passes,
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            entry_rank=self.entry_rank,
            lora_rank=self.lora_rank,
            lora_scale=self.lora_scale,
            control=self.control,
            entries={q: ew.zeroed() for q, ew in self.entries.items()},
            core_lora_by_pass={
                q: {lid: ll.zeroed() for lid, ll in lmap.items()}
                for q, lmap in self.core_lora_by_pass.items()
            },
            coda_lora={lid: ll.zeroed() for lid, ll in self.coda_lora.items()},
            mixers_by_pass={
                q: {lid: mx.zeroed() for lid, mx in mmap.items()}
                for q, mmap in self.mixers_by_pass.items()
            },
            lora_round=self.lora_round,
            clamp_pass_slot=self.clamp_pass_slot,
        )


def make_zero_bundle(
    *,
    hidden_size: int = 8192,
    num_layers: int = 64,
    num_dense_blocks: int = 1,
    core_start: Optional[int] = None,
    core_end: Optional[int] = None,
    passes: int = 2,
    entry_rank: int = 64,
) -> LoopAdapterBundle:
    """Create a synthetic zero-gate / zero-LoRA identity bundle for day-0 testing."""
    if core_start is None or core_end is None:
        core_start, core_end = default_core_span_for_layers(num_layers, num_dense_blocks)
    eff_passes = max(2, int(passes))
    entries = {
        q: WorkspaceEntryWeights(
            gs=torch.zeros((1, hidden_size), dtype=torch.float32),
            gm=torch.zeros((1, hidden_size), dtype=torch.float32),
            a=torch.zeros((2 * hidden_size, entry_rank), dtype=torch.float32),
            b=torch.zeros((entry_rank, hidden_size), dtype=torch.float32),
            is_zero=True,
        )
        for q in range(1, eff_passes)
    }
    return LoopAdapterBundle(
        format_name="synthetic-zero",
        core_start=int(core_start),
        core_end=int(core_end),
        passes=eff_passes,
        hidden_size=int(hidden_size),
        hc_mult=1,
        entry_rank=int(entry_rank),
        lora_rank=16,
        lora_scale=2.0,
        control=False,
        entries=entries,
        core_lora_by_pass={q: {} for q in range(1, eff_passes)},
        coda_lora={},
    )


_ERGO_LORA_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wqkv", ("attention.wqkv", "attn.wqkv", "self_attn.qkv_proj", "attn.linears.wqkv", "wqkv")),
    ("wq", ("attention.wq", "attn.wq", "self_attn.q_proj", "attn.linears.wq", "q_proj", "wq")),
    ("wk", ("attention.wk", "attn.wk", "self_attn.k_proj", "attn.linears.wk", "k_proj", "wk")),
    ("wv", ("attention.wv", "attn.wv", "self_attn.v_proj", "attn.linears.wv", "v_proj", "wv")),
    ("wkv", ("attention.wkv", "attn.wkv", "attn.linears.wkv", "wkv")),
    ("wo", ("attention.wo", "attn.wo", "self_attn.o_proj", "attn.linears.wo", "o_proj", "wo")),
    (
        "router",
        (
            "feed_forward.gate_kernel",
            "feed_forward.router",
            "ffn.gate_kernel",
            "ffn.router",
            "mlp.gate",
            "gate_kernel",
            "router",
        ),
    ),
    (
        "shexp_up",
        (
            "feed_forward.shared_up_proj",
            "ffn.shared_up_proj",
            "ffn.shared_experts.up_proj",
            "ffn.shared_experts.w1",
            "mlp.shared_expert.up_proj",
            "shared_up_proj",
            "shexp_up",
        ),
    ),
    (
        "shexp_down",
        (
            "feed_forward.shared_down_proj",
            "ffn.shared_down_proj",
            "ffn.shared_experts.down_proj",
            "ffn.shared_experts.w2",
            "mlp.shared_expert.down_proj",
            "shared_down_proj",
            "shexp_down",
        ),
    ),
    ("mlp_up", ("feed_forward.up", "ffn.up", "mlp.up_proj")),
    ("mlp_down", ("feed_forward.down", "ffn.down", "mlp.down_proj")),
)

_TARGET_NAME_TO_FIELD: dict[str, str] = {
    "wqkv": "wqkv",
    "wq": "wq",
    "q_proj": "wq",
    "wk": "wk",
    "k_proj": "wk",
    "wv": "wv",
    "v_proj": "wv",
    "wkv": "wkv",
    "wo": "wo",
    "o_proj": "wo",
    "router": "router",
    "gate": "router",
    "gate_kernel": "router",
    "shexp_up": "shexp_up",
    "shared_up_proj": "shexp_up",
    "shexp_w1": "shexp_up",
    "shexp_down": "shexp_down",
    "shared_down_proj": "shexp_down",
    "shexp_w2": "shexp_down",
    "mlp_up": "mlp_up",
    "mlp_down": "mlp_down",
}


def _orient_lora_pair(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    layout: str = "auto",
    expected_rank: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize `(lora_a, lora_b)` to trainer layout `(A: [in_dim, r], B: [r, out_dim])` FP32.

    * `layout="trainer"`: `a` is already `[in, r]`, `b` is `[r, out]` (`sushi` / `kforge`).
    * `layout="peft"`:    `a` is `[r, in]`, `b` is `[out, r]` (`loopedqwen` / PEFT `.lora_A.weight`).
    * `layout="auto"`:    infer unambiguously from inner rank dimension (and `expected_rank` when
                          `in_dim == out_dim`), raising `ValueError` on incompatible shapes.
    """
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    if af.ndim != 2 or bf.ndim != 2:
        raise ValueError(f"Expected 2D LoRA factors, got A={tuple(af.shape)}, B={tuple(bf.shape)}")

    if layout == "trainer":
        if af.shape[1] != bf.shape[0]:
            raise ValueError(
                f"Trainer LoRA rank mismatch: A={tuple(af.shape)} vs B={tuple(bf.shape)}"
            )
        if expected_rank is not None and af.shape[1] != expected_rank:
            raise ValueError(
                f"Trainer LoRA rank {af.shape[1]} != expected rank {expected_rank}"
            )
        return af.contiguous(), bf.contiguous()

    if layout == "peft":
        if af.shape[0] != bf.shape[1]:
            raise ValueError(
                f"PEFT/loopedqwen LoRA rank mismatch: A={tuple(af.shape)} vs B={tuple(bf.shape)}"
            )
        if expected_rank is not None and af.shape[0] != expected_rank:
            raise ValueError(
                f"PEFT/loopedqwen LoRA rank {af.shape[0]} != expected rank {expected_rank}"
            )
        return af.t().contiguous(), bf.t().contiguous()

    trainer_match = af.shape[1] == bf.shape[0]
    peft_match = af.shape[0] == bf.shape[1]
    if not trainer_match and not peft_match:
        raise ValueError(
            f"Incompatible LoRA factor shapes: A={tuple(af.shape)}, B={tuple(bf.shape)}"
        )
    if trainer_match and not peft_match:
        return af.contiguous(), bf.contiguous()
    if peft_match and not trainer_match:
        return af.t().contiguous(), bf.t().contiguous()
    # Both match (`in_dim == out_dim`): disambiguate with `expected_rank` first
    if expected_rank is not None:
        if af.shape[1] == expected_rank and af.shape[0] != expected_rank:
            return af.contiguous(), bf.contiguous()
        if af.shape[0] == expected_rank and af.shape[1] != expected_rank:
            return af.t().contiguous(), bf.t().contiguous()
    if af.shape[1] <= af.shape[0]:
        return af.contiguous(), bf.contiguous()
    return af.t().contiguous(), bf.t().contiguous()


def _extract_ergo_lora_for_layer(
    layer_tensors: dict[str, torch.Tensor],
    *,
    scale: float,
    default_layout: str = "trainer",
    expected_rank: Optional[int] = None,
    expected_targets: Optional[list[str]] = None,
) -> ErgoLayerLoRA:
    """Extract all matching Ergo LoRA pairs from a single layer's stripped-prefix key map."""
    ll = ErgoLayerLoRA()
    consumed: set[str] = set()

    for field_name, suffixes in _ERGO_LORA_PATTERNS:
        for suf in suffixes:
            ka: Optional[str] = None
            kb: Optional[str] = None
            is_peft_weight = False
            for cand_a, cand_b, peft_flag in (
                (f"{suf}.lora_a", f"{suf}.lora_b", False),
                (f"{suf}.lora_A.weight", f"{suf}.lora_B.weight", True),
                (f"{suf}.lora_A", f"{suf}.lora_B", True),
            ):
                if cand_a in layer_tensors and cand_b in layer_tensors:
                    ka, kb, is_peft_weight = cand_a, cand_b, peft_flag
                    break
            if ka is None:
                ka = next(
                    (
                        k
                        for k in layer_tensors
                        if k not in consumed
                        and (k.endswith(f".{suf}.lora_a") or k.endswith(f".{suf}.lora_A.weight"))
                    ),
                    None,
                )
                if ka is not None:
                    if ka.endswith(".lora_a"):
                        kb_cand = ka[: -len(".lora_a")] + ".lora_b"
                    else:
                        kb_cand = ka[: -len(".lora_A.weight")] + ".lora_B.weight"
                        is_peft_weight = True
                    if kb_cand in layer_tensors:
                        kb = kb_cand
            if ka is not None and kb is not None and ka not in consumed and kb not in consumed:
                raw_a = layer_tensors[ka].to(torch.float32)
                raw_b = layer_tensors[kb].to(torch.float32)
                pair_layout = "peft" if is_peft_weight else default_layout
                a_norm, b_norm = _orient_lora_pair(
                    raw_a, raw_b, layout=pair_layout, expected_rank=expected_rank
                )
                if not (torch.isfinite(a_norm).all() and torch.isfinite(b_norm).all()):
                    raise ValueError(f"Non-finite LoRA tensor in {ka} / {kb}")
                setattr(ll, field_name, (a_norm, b_norm, float(scale)))
                consumed.add(ka)
                consumed.add(kb)
                break

    # Refuse any unconsumed LoRA keys (especially routed-expert `rexp_*` which fused MoE kernels do not apply)
    unconsumed = [
        k
        for k in sorted(layer_tensors)
        if k not in consumed
        and (
            k.endswith((".lora_a", ".lora_b", ".lora_A", ".lora_B", ".lora_A.weight", ".lora_B.weight"))
        )
    ]
    if unconsumed:
        if any("experts_shared" in k or "rexp_" in k for k in unconsumed):
            raise NotImplementedError(
                f"Routed-expert LoRA ({unconsumed[0]}) is not supported in vLLM's fused MoE kernel"
            )
        raise ValueError(f"Unrecognized Ergo LoRA tensor keys: {unconsumed}")

    if expected_targets is not None:
        for tgt in expected_targets:
            if tgt in ("rexp_up", "rexp_down"):
                raise NotImplementedError(
                    f"Routed-expert LoRA target {tgt!r} is not supported in vLLM's fused MoE kernel"
                )
            mapped = _TARGET_NAME_TO_FIELD.get(tgt)
            if mapped is None:
                raise ValueError(f"Unsupported Ergo LoRA target {tgt!r} in adapter_config.json")
            if getattr(ll, mapped) is None:
                raise ValueError(
                    f"Declared target {tgt!r} ({mapped}) missing from layer keys {sorted(layer_tensors)}"
                )
    return ll


def _load_sushi_adapter_dir(adapter_dir: Path, expected_scale: float) -> dict[int, ErgoLayerLoRA]:
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(
            f"Adapter directory {adapter_dir} must contain adapter_config.json and adapter.safetensors"
        )
    cfg = json.loads(cfg_path.read_text())
    want_sha = cfg.get("adapter_sha256")
    if not want_sha:
        raise ValueError(f"{cfg_path}: missing required adapter_sha256")
    got_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    if got_sha != want_sha:
        raise ValueError(
            f"{st_path}: sha256 mismatch (expected {want_sha}, got {got_sha})"
        )
    rank = int(cfg["rank"])
    alpha = float(cfg["alpha"])
    scale = float(alpha / rank)
    if abs(scale - float(expected_scale)) > 1e-5:
        raise ValueError(
            f"{adapter_dir}: alpha/rank={scale} disagrees with loop.json lora_scale={expected_scale}"
        )
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    expected_targets = cfg.get("targets")
    tensors = load_safetensors(str(st_path))

    out: dict[int, ErgoLayerLoRA] = {}
    matched_keys: set[str] = set()
    for lid in layer_ids:
        prefixes = (
            f"blocks.{lid}.",
            f"layers.{lid}.",
            f"model.layers.{lid}.",
        )
        sub: dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            for pfx in prefixes:
                if k.startswith(pfx):
                    sub[k[len(pfx) :]] = v
                    matched_keys.add(k)
                    break
        if not sub:
            raise ValueError(f"No LoRA tensors found for layer {lid} in {st_path}")
        out[lid] = _extract_ergo_lora_for_layer(
            sub,
            scale=scale,
            default_layout="trainer",
            expected_rank=rank,
            expected_targets=list(expected_targets) if expected_targets is not None else None,
        )
    unconsumed = set(tensors.keys()) - matched_keys
    if unconsumed:
        raise ValueError(
            f"{st_path}: unrecognized or out-of-scope LoRA tensor keys: {sorted(unconsumed)[:5]}"
        )
    return out


def _load_sushi_export_bundle(export_dir: Path) -> LoopAdapterBundle:
    meta = json.loads((export_dir / "loop.json").read_text())
    fmt = meta.get("format", "")
    if fmt not in ACCEPTED_SUSHI_LOOP_FORMATS:
        raise ValueError(
            f"{export_dir}/loop.json: unsupported format {fmt!r}, expected {SUSHI_ERGO_LOOP_FORMAT!r}"
        )
    entry_path = export_dir / "entry.safetensors"
    if "entry_sha256" not in meta:
        raise ValueError(f"{export_dir}/loop.json: missing required entry_sha256")
    got_sha = hashlib.sha256(entry_path.read_bytes()).hexdigest()
    if got_sha != meta["entry_sha256"]:
        raise ValueError(f"{entry_path}: sha256 mismatch against loop.json")

    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    if core_start < 0 or core_start >= core_end:
        raise ValueError(f"Invalid core span [{core_start}, {core_end}) in {export_dir}/loop.json")
    passes = int(meta["passes"])
    hidden = int(meta["hidden"])
    hc_mult = int(meta.get("hc_mult", 1))
    entry_rank = int(meta["entry_rank"])
    lora_rank = int(meta["lora_rank"])
    lora_scale = float(meta["lora_scale"])
    lora_round = str(meta.get("lora_round", "trainer"))
    control = bool(meta.get("control", False))

    et = load_safetensors(str(entry_path))
    entries: dict[int, WorkspaceEntryWeights] = {}
    consumed_entry: set[str] = set()
    for q in range(1, passes):
        for sfx in ("gs", "gm", "a", "b"):
            consumed_entry.add(f"entry.p{q}.{sfx}")
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm = et[f"entry.p{q}.gm"].to(torch.float32)
        a = et[f"entry.p{q}.a"].to(torch.float32)
        b = et[f"entry.p{q}.b"].to(torch.float32)
        for name, t, want in (
            ("gs", gs, (hc_mult, hidden)),
            ("gm", gm, (hc_mult, hidden)),
            ("a", a, (2 * hidden, entry_rank)),
            ("b", b, (entry_rank, hidden)),
        ):
            if tuple(t.shape) != want:
                raise ValueError(
                    f"entry.p{q}.{name} shape {tuple(t.shape)} != expected {want}"
                )
            if not torch.isfinite(t).all():
                raise ValueError(f"entry.p{q}.{name} contains non-finite values")
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)
    extra_entry = set(et.keys()) - consumed_entry
    if extra_entry:
        raise ValueError(f"{entry_path}: unexpected extra entry tensor keys: {sorted(extra_entry)[:5]}")

    adapters = meta.get("adapters") or {}
    if "core" in adapters and not (export_dir / "core").is_dir():
        raise FileNotFoundError(f"{export_dir}/loop.json declares 'core' adapter, but {export_dir / 'core'} is missing")
    if "coda" in adapters and not (export_dir / "coda").is_dir():
        raise FileNotFoundError(f"{export_dir}/loop.json declares 'coda' adapter, but {export_dir / 'coda'} is missing")
    shared_core = (
        _load_sushi_adapter_dir(export_dir / "core", lora_scale)
        if "core" in adapters
        else {}
    )
    for lid in shared_core:
        if not (core_start <= lid < core_end):
            raise ValueError(f"Core LoRA layer {lid} outside [{core_start}, {core_end})")

    coda_lora = (
        _load_sushi_adapter_dir(export_dir / "coda", lora_scale)
        if "coda" in adapters
        else {}
    )
    for lid in coda_lora:
        if lid < core_end:
            raise ValueError(f"Coda LoRA layer {lid} precedes core_end={core_end}")

    core_by_pass = {q: shared_core for q in range(1, passes)}
    return LoopAdapterBundle(
        format_name=str(fmt),
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden,
        hc_mult=hc_mult,
        entry_rank=entry_rank,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora_by_pass=core_by_pass,
        coda_lora=coda_lora,
        lora_round=lora_round,
    )


def _infer_trainer_lora_round(loop_dir: Path, cfg: dict[str, Any]) -> str:
    tr = cfg.get("training") or {}
    for src in (tr, tr.get("cfg") or {}, cfg):
        if isinstance(src, dict) and "lora_round" in src:
            return str(src["lora_round"])
    st = loop_dir.parent / "state.json"
    if st.is_file():
        s = json.loads(st.read_text())
        if "lora_round" in s:
            return str(s["lora_round"])
    return "trainer"


def _load_trainer_loop_bundle(loop_dir: Path) -> LoopAdapterBundle:
    cfg = json.loads((loop_dir / "loop_config.json").read_text())
    fmt = cfg.get("format", "exl3-mlx-ergo-loop-v1")
    if fmt not in TRAINER_ERGO_LOOP_FORMATS:
        raise ValueError(f"{loop_dir}/loop_config.json: unsupported format {fmt!r}")

    st_path = loop_dir / "loop.safetensors"
    if "loop_sha256" in cfg:
        got_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
        if got_sha != cfg["loop_sha256"]:
            raise ValueError(f"{st_path}: sha256 mismatch against loop_config.json")

    spec = cfg.get("spec", cfg)
    core_start = int(spec["core_start"])
    core_end = int(spec["core_end"])
    if core_start < 0 or core_start >= core_end:
        raise ValueError(f"Invalid trainer core [{core_start}, {core_end})")
    passes = int(spec["passes"])
    lora_mode = str(spec.get("lora_mode", "stem"))
    if lora_mode not in ("stem", "separate"):
        raise ValueError(f"Unsupported trainer lora_mode={lora_mode!r}; expected 'stem' or 'separate'")
    entry_rank = int(spec["entry_rank"])
    lora_rank = int(spec["lora_rank"])

    tcfg = (cfg.get("training") or {}).get("cfg") or {}
    lora_scale = float(tcfg.get("scale", cfg.get("lora_scale", 2.0)))
    control = bool(tcfg.get("control", cfg.get("control", False)))
    lora_round = _infer_trainer_lora_round(loop_dir, cfg)

    tensors = load_safetensors(str(st_path))
    gs1 = tensors["loop.entry.p1.gs"].to(torch.float32)
    hc_mult, hidden = (1, int(gs1.shape[0])) if gs1.ndim == 1 else (int(gs1.shape[0]), int(gs1.shape[1]))

    entries: dict[int, WorkspaceEntryWeights] = {}
    consumed_trainer_keys: set[str] = set()
    for q in range(1, passes):
        for sfx in ("gs", "gm", "a", "b"):
            consumed_trainer_keys.add(f"loop.entry.p{q}.{sfx}")
        gs = tensors[f"loop.entry.p{q}.gs"].to(torch.float32)
        gm = tensors[f"loop.entry.p{q}.gm"].to(torch.float32)
        if gs.ndim == 1:
            gs = gs.unsqueeze(0)
        if gm.ndim == 1:
            gm = gm.unsqueeze(0)
        a = tensors[f"loop.entry.p{q}.a"].to(torch.float32)
        b = tensors[f"loop.entry.p{q}.b"].to(torch.float32)
        for name, t, want in (
            ("gs", gs, (hc_mult, hidden)),
            ("gm", gm, (hc_mult, hidden)),
            ("a", a, (2 * hidden, entry_rank)),
            ("b", b, (entry_rank, hidden)),
        ):
            if tuple(t.shape) != want:
                raise ValueError(f"loop.entry.p{q}.{name}: shape {tuple(t.shape)} != {want}")
            if not torch.isfinite(t).all():
                raise ValueError(f"loop.entry.p{q}.{name}: contains non-finite values")
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = WorkspaceEntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    def parse_part(prefix: str) -> dict[int, ErgoLayerLoRA]:
        by_layer: dict[int, dict[str, torch.Tensor]] = {}
        for k, v in tensors.items():
            if not k.startswith(prefix):
                continue
            rem = k[len(prefix) :]
            for lpfx in ("blocks.", "layers."):
                if rem.startswith(lpfx):
                    parts = rem[len(lpfx) :].split(".", 1)
                    if len(parts) == 2 and parts[0].isdigit():
                        by_layer.setdefault(int(parts[0]), {})[parts[1]] = v
                        consumed_trainer_keys.add(k)
                        break
        return {
            lid: _extract_ergo_lora_for_layer(
                sub,
                scale=lora_scale,
                default_layout="trainer",
                expected_rank=lora_rank,
            )
            for lid, sub in sorted(by_layer.items())
        }

    if lora_mode == "stem":
        shared_core = parse_part("loop.core.")
        core_by_pass = {q: shared_core for q in range(1, passes)}
        coda_lora = parse_part("loop.coda.")
    else:
        core_by_pass = {q: parse_part(f"loop.p{q}.") for q in range(1, passes)}
        coda_lora = parse_part("loop.coda.")

    unconsumed_trainer = set(tensors.keys()) - consumed_trainer_keys
    if unconsumed_trainer:
        raise ValueError(
            f"{st_path}: Unsupported or unconsumed tensor keys for lora_mode={lora_mode!r}: "
            f"{sorted(unconsumed_trainer)[:5]}"
        )

    return LoopAdapterBundle(
        format_name=str(fmt),
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden,
        hc_mult=hc_mult,
        entry_rank=entry_rank,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        control=control,
        entries=entries,
        core_lora_by_pass=core_by_pass,
        coda_lora=coda_lora,
        lora_round=lora_round,
    )


def _clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def _fold_loopedqwen_lora(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    max_slot: Optional[int],
) -> Optional[LoRAPairWithScale]:
    """Load `(lora_a [r, in], lora_b [out, r])` from `loopedqwen` layout and fold both
    per-rank `pass_delta`/`rem_delta` gates AND scalar/rank/channel `g_base` gates cleanly.
    """
    ka, kb = f"{prefix}.lora_a", f"{prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a_raw = tensors[ka].to(torch.float32)
    b_raw = tensors[kb].to(torch.float32)
    a_norm, b_norm = _orient_lora_pair(a_raw, b_raw, layout="peft")
    if not (torch.isfinite(a_norm).all() and torch.isfinite(b_norm).all()):
        raise ValueError(f"Non-finite LoRA tensor in {ka} / {kb}")

    rank = a_norm.shape[1]
    eff_scale = (
        float(lora_alpha) / float(rank)
        if (rank > 0 and float(lora_alpha) > 0.0)
        else (1.0 if rank > 0 else 0.0)
    )

    # 1. `loopedqwen` per-rank `(1 + pass_delta[pi] + rem_delta[ri])` gates (`layers.py:657-666`)
    kp, kr = f"{prefix}.pass_delta", f"{prefix}.rem_delta"
    if per_pass and p_idx is not None and rem_idx is not None and kp in tensors and kr in tensors:
        ns = tensors[kp].shape[0]
        pi = _clamp_slot(p_idx, ns, max_slot)
        ri = _clamp_slot(rem_idx, ns, max_slot)
        rank_gate = (
            torch.ones(rank, dtype=torch.float32)
            + tensors[kp][pi].to(torch.float32)
            + tensors[kr][ri].to(torch.float32)
        )
        if rank_gate.shape != (rank,):
            raise ValueError(f"{kp}: expected rank gate shape ({rank},), got {tuple(rank_gate.shape)}")
        b_norm = (b_norm * rank_gate.unsqueeze(1)).contiguous()

    # 2. Optional `g_base` (+ `g_pass` / `g_rem`) scalar, per-rank `[r]`, or per-output `[out]` gate
    gb_key = f"{prefix}.g_base"
    if gb_key in tensors:
        g = tensors[gb_key].to(torch.float32).clone()
        gp_key, gr_key = f"{prefix}.g_pass", f"{prefix}.g_rem"
        if per_pass and p_idx is not None and rem_idx is not None and gp_key in tensors and gr_key in tensors:
            ns = tensors[gp_key].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[gp_key][pi].to(torch.float32) + tensors[gr_key][ri].to(torch.float32)
        if g.numel() == 1:
            eff_scale = eff_scale * float(g.reshape(-1)[0].item())
        elif g.shape == (rank,):
            b_norm = (b_norm * g.unsqueeze(1)).contiguous()
        elif g.shape == (b_norm.shape[1],):
            b_norm = (b_norm * g.unsqueeze(0)).contiguous()
        else:
            raise ValueError(
                f"{gb_key}: gate shape {tuple(g.shape)} incompatible with rank={rank} and out={b_norm.shape[1]}"
            )

    return (a_norm, b_norm, eff_scale)


def _load_loopedqwen_style_bundle(
    ckpt_file: Path,
    *,
    target_depth: Optional[int] = None,
    core_start_override: Optional[int] = None,
    core_end_override: Optional[int] = None,
    clamp_pass_idx: Optional[int] = None,
) -> LoopAdapterBundle:
    """Load a single-file `ckpt_*.safetensors` (+ optional `.json`) in `loopedqwen` layout."""
    meta_path = ckpt_file.with_suffix(".json")
    raw_meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    lc = dict(raw_meta.get("loop_config", raw_meta))

    tensors = load_safetensors(str(ckpt_file))
    core_start = int(core_start_override if core_start_override is not None else lc.get("core_start", 32))
    core_end = int(core_end_override if core_end_override is not None else lc.get("core_end", 48))
    if core_start < 0 or core_start >= core_end:
        raise ValueError(f"Invalid core span [{core_start}, {core_end}) in {ckpt_file}")
    core_len = core_end - core_start

    raw_tmax = raw_meta.get("T_max", lc.get("T_max", lc.get("t_max")))
    trained_passes = int(raw_tmax) if raw_tmax is not None else int(lc.get("num_passes", 3))
    eval_depth = int(target_depth) if target_depth is not None else trained_passes
    eff_passes = max(2, eval_depth)

    max_slot: Optional[int] = max(0, int(raw_tmax) - 2) if (raw_tmax is not None and int(raw_tmax) >= 2) else None
    if clamp_pass_idx is not None:
        max_slot = int(clamp_pass_idx) if max_slot is None else min(max_slot, int(clamp_pass_idx))

    per_pass = bool(lc.get("per_pass_conditioning", True))
    lora_alpha = float(lc.get("lora_alpha", 32.0))
    lora_rank = int(lc.get("lora_rank", 16))
    eff_lora_scale = (lora_alpha / float(lora_rank)) if (lora_rank > 0 and lora_alpha > 0.0) else 1.0
    norm_eps = float(lc.get("entry_norm_eps", 1e-5))

    gs_base = tensors["workspace_entry.g_state_base"].to(torch.float32)
    hidden = int(gs_base.shape[-1])
    entry_a = tensors["workspace_entry.entry_a"].to(torch.float32)
    entry_b = tensors["workspace_entry.entry_b"].to(torch.float32)
    # `loopedqwen` stores entry_a as `[r, 2*D]` and entry_b as `[D, r]` (`layers.py:126-127, 289-290`)
    a_t, b_t = _orient_lora_pair(entry_a, entry_b, layout="peft")
    if a_t.shape[0] != 2 * hidden or b_t.shape[1] != hidden:
        raise ValueError(
            f"workspace_entry shapes A={tuple(entry_a.shape)}, B={tuple(entry_b.shape)} "
            f"do not match [r, {2 * hidden}] and [{hidden}, r]"
        )
    entry_rank = int(a_t.shape[1])

    norm_s_w = tensors.get("workspace_entry.norm_s.weight")
    norm_a_w = tensors.get("workspace_entry.norm_a.weight")
    for t_chk in (gs_base, a_t, b_t, norm_s_w, norm_a_w):
        if t_chk is not None and not torch.isfinite(t_chk).all():
            raise ValueError(f"Non-finite workspace_entry tensor in {ckpt_file}")

    entries: dict[int, WorkspaceEntryWeights] = {}
    mixers_by_pass: dict[int, dict[int, CrossPassMixerWeights]] = {}
    core_by_pass: dict[int, dict[int, ErgoLayerLoRA]] = {}

    for p in range(1, eff_passes):
        p_idx = p - 1
        rem_idx = max(0, eff_passes - 1 - p)
        gs = gs_base.clone()
        gm = tensors["workspace_entry.g_mix_base"].to(torch.float32).clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].to(torch.float32) + tensors["workspace_entry.g_state_rem"][ri].to(torch.float32)
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].to(torch.float32) + tensors["workspace_entry.g_mix_rem"][ri].to(torch.float32)
        if gs.ndim == 1:
            gs = gs.unsqueeze(0)
        if gm.ndim == 1:
            gm = gm.unsqueeze(0)
        if not (torch.isfinite(gs).all() and torch.isfinite(gm).all()):
            raise ValueError(f"Non-finite workspace_entry gates on pass {p} in {ckpt_file}")
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[p] = WorkspaceEntryWeights(
            gs=gs,
            gm=gm,
            a=a_t,
            b=b_t,
            is_zero=is_zero,
            norm_s_weight=None if norm_s_w is None else norm_s_w.to(torch.float32),
            norm_a_weight=None if norm_a_w is None else norm_a_w.to(torch.float32),
            norm_eps=norm_eps,
        )

        p_mixers: dict[int, CrossPassMixerWeights] = {}
        p_loras: dict[int, ErgoLayerLoRA] = {}
        for i in range(core_len):
            lid = core_start + i
            mpfx = f"core_steps.{i}.mixer."
            if f"{mpfx}mix_a" in tensors:
                g = tensors[f"{mpfx}gamma"].to(torch.float32).clone()
                dk = tensors[f"{mpfx}delta_kappa"].to(torch.float32).clone()
                if per_pass and f"{mpfx}gamma_pass" in tensors:
                    ns = tensors[f"{mpfx}gamma_pass"].shape[0]
                    pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
                    g = g + tensors[f"{mpfx}gamma_pass"][pi].to(torch.float32) + tensors[f"{mpfx}gamma_rem"][ri].to(torch.float32)
                    dk = dk + tensors[f"{mpfx}dkappa_pass"][pi].to(torch.float32) + tensors[f"{mpfx}dkappa_rem"][ri].to(torch.float32)
                mix_a_raw = tensors[f"{mpfx}mix_a"].to(torch.float32)
                mix_b_raw = tensors[f"{mpfx}mix_b"].to(torch.float32)
                mix_a, mix_b = _orient_lora_pair(mix_a_raw, mix_b_raw, layout="peft")
                norm_w = tensors[f"{mpfx}norm.weight"].to(torch.float32)
                for mt_chk in (norm_w, mix_a, mix_b, g, dk):
                    if not torch.isfinite(mt_chk).all():
                        raise ValueError(f"Non-finite CrossPassMixer tensor at step {i} in {ckpt_file}")
                m_zero = bool(torch.count_nonzero(g) == 0 and torch.count_nonzero(dk) == 0)
                p_mixers[lid] = CrossPassMixerWeights(
                    norm_weight=norm_w,
                    mix_a=mix_a,
                    mix_b=mix_b,
                    g_eff=g,
                    dk_eff=dk,
                    is_zero=m_zero,
                    norm_eps=norm_eps,
                )

            lpfx = f"core_steps.{i}.layer"
            ll = _extract_loopedqwen_layer(
                tensors,
                lpfx,
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                max_slot=max_slot,
            )
            if not ll.is_empty():
                p_loras[lid] = ll

        if p_mixers:
            mixers_by_pass[p] = p_mixers
        core_by_pass[p] = p_loras

    coda_indices = sorted({
        int(k.split(".", 2)[1])
        for k in tensors
        if k.startswith("coda.") and len(k.split(".", 2)) >= 2 and k.split(".", 2)[1].isdigit()
    })
    coda_lora: dict[int, ErgoLayerLoRA] = {}
    for j in coda_indices:
        ll = _extract_loopedqwen_layer(
            tensors,
            f"coda.{j}",
            lora_alpha=lora_alpha,
            p_idx=None,
            rem_idx=None,
            per_pass=False,
            max_slot=max_slot,
        )
        if not ll.is_empty():
            coda_lora[core_end + j] = ll

    return LoopAdapterBundle(
        format_name="looped-ergo-ckpt-v1",
        core_start=core_start,
        core_end=core_end,
        passes=eff_passes,
        hidden_size=hidden,
        hc_mult=1,
        entry_rank=entry_rank,
        lora_rank=lora_rank,
        lora_scale=eff_lora_scale,
        control=False,
        entries=entries,
        core_lora_by_pass=core_by_pass,
        coda_lora=coda_lora,
        mixers_by_pass=mixers_by_pass,
        clamp_pass_slot=max_slot,
    )


def _extract_loopedqwen_layer(
    tensors: dict[str, torch.Tensor],
    layer_prefix: str,
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    max_slot: Optional[int],
) -> ErgoLayerLoRA:
    ll = ErgoLayerLoRA()
    consumed_prefixes: set[str] = set()
    for field_name, suffixes in _ERGO_LORA_PATTERNS:
        for suf in suffixes:
            cand_pfx = f"{layer_prefix}.{suf}"
            pair = _fold_loopedqwen_lora(
                tensors,
                cand_pfx,
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                max_slot=max_slot,
            )
            if pair is not None:
                setattr(ll, field_name, pair)
                consumed_prefixes.add(cand_pfx)
                break

    unconsumed = [
        k
        for k in sorted(tensors)
        if k.startswith(f"{layer_prefix}.")
        and k.endswith((".lora_a", ".lora_b"))
        and k.rsplit(".", 1)[0] not in consumed_prefixes
    ]
    if unconsumed:
        if any("experts_shared" in k or "rexp_" in k for k in unconsumed):
            raise NotImplementedError(
                f"Routed-expert LoRA ({unconsumed[0]}) is not supported in vLLM's fused MoE kernel"
            )
        raise ValueError(f"Unrecognized LoRA keys under {layer_prefix!r}: {unconsumed}")
    return ll


def load_loop_bundle(
    loop_dir: Union[str, Path],
    *,
    zero: bool = False,
    target_depth: Optional[int] = None,
    hidden_size: int = 8192,
    num_layers: int = 64,
    num_dense_blocks: int = 1,
    core_start_override: Optional[int] = None,
    core_end_override: Optional[int] = None,
    clamp_pass_idx: Optional[int] = None,
) -> LoopAdapterBundle:
    """Load any supported Looped Ergo checkpoint format (or `'zero'` synthetic bundle)."""
    if str(loop_dir).strip().lower() in ("zero", "none", "identity"):
        eff_passes = max(2, int(target_depth)) if target_depth is not None else 2
        bundle = make_zero_bundle(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_dense_blocks=num_dense_blocks,
            core_start=core_start_override,
            core_end=core_end_override,
            passes=eff_passes,
        )
        if clamp_pass_idx is not None:
            bundle = replace(bundle, clamp_pass_slot=int(clamp_pass_idx))
        return bundle

    p = Path(loop_dir)
    if p.is_file() and p.suffix == ".safetensors":
        bundle = _load_loopedqwen_style_bundle(
            p,
            target_depth=target_depth,
            core_start_override=core_start_override,
            core_end_override=core_end_override,
            clamp_pass_idx=clamp_pass_idx,
        )
    elif (p / "loop.json").is_file():
        bundle = _load_sushi_export_bundle(p)
    elif (p / "loop_config.json").is_file():
        bundle = _load_trainer_loop_bundle(p)
    elif (p / "loop" / "loop_config.json").is_file():
        bundle = _load_trainer_loop_bundle(p / "loop")
    else:
        raise FileNotFoundError(
            f"{p}: unrecognized Ergo loop checkpoint (expected loop.json, "
            f"loop_config.json, loop/loop_config.json, *.safetensors, or 'zero')."
        )

    if core_start_override is not None and core_end_override is not None:
        if (bundle.core_start, bundle.core_end) != (int(core_start_override), int(core_end_override)):
            raise ValueError(
                f"Checkpoint core [{bundle.core_start}, {bundle.core_end}) disagrees with "
                f"override [{core_start_override}, {core_end_override})"
            )
    if clamp_pass_idx is not None and bundle.clamp_pass_slot is None:
        bundle = replace(bundle, clamp_pass_slot=int(clamp_pass_idx))

    return bundle.zeroed() if zero else bundle
