#!/usr/bin/env python3
"""Gate 0 / Gate 1 verification harness for Looped Amazon Ergo (`vllm_ergo_loop`).

Modes:
  1. `--mode cpu-ref` (runs anywhere with PyTorch, zero GPU/vLLM needed):
     Builds a tiny 8-layer `ErgoForCausalLM` model in pure PyTorch matching upstream
     `tests/models/ergo/test_model.py` (`L0` dense ReLU², `L1..7` 8-expert ReLU² MoE with
     per-expert output RMSNorm + shared expert, 3:1 SWA-8 RoPE + Global NoPE), exports
     `sushi-ergo-loop-v1` bundles, and verifies:
       - Gate 0a: `depth=1` == stock bitwise
       - Gate 0b: `depth=2` & `depth=3` with zero gates/LoRA-B == stock bitwise across
         prefill + autoregressive decode (proving per-pass SWA & global NoPE KV isolation)
       - Gate 1:  `depth=2` & `depth=3` with open gates, 5-site LoRAs, and `LoopCD-Hidden`
         prefill == token-by-token decode to FP32/BF16 precision.

  2. `--mode tiny-vllm` (runs on any CUDA GPU with `vllm.models.ergo` installed, ~50 MB VRAM):
     Writes a tiny 8-layer `ErgoForCausalLM` HF checkpoint in released `[first:end]` expert
     slab layout and runs `vllm.LLM` subprocess checks for stock vs `T=1` vs `T=2(zero)`
     (both eager and compiled/CUDA-graphed) vs `T=2(nonzero + LoopCD)` + worker RPC checks.

  3. `--mode quant --model <hf_repo_or_dir> [--tp 4]` (day-0 check for real small quants!):
     Runs Gate 0 (`T=1` vs `T=2` with `ERGO_LOOP_DIR=zero` or `--adapter <dir> --zero`) on any
     quantized `ErgoForCausalLM` checkpoint (`MXFP4`, `NVFP4`, `compressed-tensors`, `Marlin`),
     automatically passing `--enable-expert-parallel` when `--tp > 1`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "vllm_ergo_loop"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from export_sushi_ergo import export_bundle_to_sushi, make_synthetic_ergo_bundle  # noqa: E402
from vllm_ergo_loop.config import ErgoLoopRuntimeConfig  # noqa: E402
from vllm_ergo_loop.math_ops import ShardedErgoLayerLoRA, load_loop_bundle  # noqa: E402
from vllm_ergo_loop.modeling import run_looped_ergo_forward  # noqa: E402

TINY_ERGO_CONFIG: dict[str, Any] = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "hidden_size": 128,
    "num_hidden_layers": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 256,
    "max_position_embeddings": 256,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 8,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
    "eos_token_id": 1,
    "moe_intermediate_size": 64,
    "shared_intermediate_size": 96,
    "first_dense_intermediate_size": 192,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_dense_blocks": 1,
    "moe_routing_method": "sigmoid_topk",
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
    "moe_routed_scaling_factor": 2.0,
}


def build_tiny_ergo_state(config: dict[str, Any], seed: int = 0) -> dict[str, torch.Tensor]:
    """Generate random weights in the exact `Amazon-FMR/Ergo` checkpoint layout."""
    g = torch.Generator().manual_seed(seed)
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    num_experts = config["num_experts"]

    def w(*shape: int, std: Optional[float] = None, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        s = std if std is not None else (shape[-2] ** -0.5 if len(shape) > 1 else 1.0)
        return (torch.randn(*shape, generator=g) * s).to(dtype)

    def linear(in_f: int, out_f: int) -> torch.Tensor:
        return w(in_f, out_f).t().contiguous()

    def norm(*shape: int) -> torch.Tensor:
        return (1.0 + 0.1 * torch.randn(*shape, generator=g)).to(torch.float32)

    state: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": w(config["vocab_size"], hidden, std=1.0, dtype=torch.float32),
        "norm.weight": norm(hidden),
        "output.weight": linear(hidden, config["vocab_size"]),
    }
    for layer in range(config["num_hidden_layers"]):
        p = f"layers.{layer}."
        state.update({
            p + "attention_norm.weight": norm(hidden),
            p + "attention.wqkv.weight": linear(hidden, (heads + 2 * kv_heads) * head_dim),
            p + "attention.wo.weight": linear(heads * head_dim, hidden),
            p + "attention.q_norm.weight": norm(head_dim),
            p + "attention.k_norm.weight": norm(head_dim),
            p + "post_attention_norm.weight": norm(hidden),
            p + "post_attention_residual.scale": torch.randn(hidden, generator=g),
            p + "ffn_norm.weight": norm(hidden),
            p + "post_ffn_norm.weight": norm(hidden),
            p + "post_ffn_residual.scale": torch.randn(hidden, generator=g) + 1.0,
        })
        if layer < config["num_dense_blocks"]:
            inner = config["first_dense_intermediate_size"]
            state[p + "feed_forward.up.weight"] = linear(hidden, inner)
            state[p + "feed_forward.down.weight"] = linear(inner, hidden)
        else:
            inner = config["moe_intermediate_size"]
            shared = config["shared_intermediate_size"]
            state.update({
                p + "feed_forward.gate_kernel": w(hidden, num_experts).float(),
                p + "feed_forward.router_bias": 0.1 * torch.randn(num_experts, generator=g),
                p + "feed_forward.up_proj": w(num_experts, hidden, inner),
                p + "feed_forward.down_proj": w(num_experts, inner, hidden),
                p + "feed_forward.expert_output_norm.scale": norm(num_experts, hidden),
                p + "feed_forward.shared_up_proj": w(hidden, shared),
                p + "feed_forward.shared_down_proj": w(shared, hidden),
                p + "feed_forward.shared_expert_output_norm.scale": norm(hidden),
            })
    return state


def write_tiny_ergo_checkpoint(path: Path, config: dict[str, Any], state: dict[str, torch.Tensor], slab: int = 4) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    entries: list[tuple[str, torch.Tensor]] = []
    for name, tensor in state.items():
        if name.endswith(("up_proj", "down_proj")) and "shared" not in name:
            for i in range(0, tensor.shape[0], slab):
                entries.append((f"{name}[{i}:{i + slab}]", tensor[i : i + slab]))
        else:
            entries.append((name, tensor))
    weight_map: dict[str, str] = {}
    for idx, (name, tensor) in enumerate(entries):
        fname = f"model-{idx + 1:05d}-of-{len(entries):05d}.safetensors"
        save_file({name: tensor.contiguous()}, str(path / fname))
        weight_map[name] = fname
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2) + "\n"
    )


def pure_torch_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: Optional[torch.Tensor] = None,
    shared_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch equivalent of `vllm/models/ergo/nvidia/ops/norm.py:residual_norm`."""
    out_dtype = branch.dtype
    b = branch.float()
    if shared is not None:
        if shared_scale is None:
            raise ValueError("shared_scale must be provided when shared is not None")
        sh = shared.float()
        sh_rms = torch.sqrt(sh.square().mean(dim=-1, keepdim=True) + eps)
        sh_normed = (sh / sh_rms * shared_scale.float()).to(torch.bfloat16).float()
        b = (b + sh_normed).to(torch.bfloat16).float()
    b_rstd = torch.rsqrt(b.square().mean(dim=-1, keepdim=True) + eps)
    b_post = b * b_rstd * post_weight.float()
    res_out = branch_coef.float() * b_post + residual_coef.float() * residual.float()
    n_rstd = torch.rsqrt(res_out.square().mean(dim=-1, keepdim=True) + eps)
    next_in = (res_out * n_rstd * next_weight.float()).to(out_dtype)
    return res_out, next_in


class ReferenceKVAttention(torch.nn.Module):
    """Stateful causal / sliding-window GQA KV cache matching `vllm` `Attention` semantics."""

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, window: Optional[int]) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.window = window
        self.k_cache: dict[int, torch.Tensor] = {}
        self.v_cache: dict[int, torch.Tensor] = {}

    def reset_cache(self) -> None:
        self.k_cache.clear()
        self.v_cache.clear()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        pos = self._current_positions
        n = q.shape[0]
        qh = q.view(n, self.num_heads, self.head_dim)
        kh = k.view(n, self.num_kv_heads, self.head_dim)
        vh = v.view(n, self.num_kv_heads, self.head_dim)
        for i in range(n):
            p = int(pos[i].item())
            self.k_cache[p] = kh[i].detach().clone()
            self.v_cache[p] = vh[i].detach().clone()

        all_pos = sorted(self.k_cache.keys())
        k_all = torch.stack([self.k_cache[p] for p in all_pos], dim=0)  # [S, Hkv, D]
        v_all = torch.stack([self.v_cache[p] for p in all_pos], dim=0)
        pos_all = torch.tensor(all_pos, device=q.device)

        rep = self.num_heads // self.num_kv_heads
        k_rep = k_all.repeat_interleave(rep, dim=1)  # [S, Hq, D]
        v_rep = v_all.repeat_interleave(rep, dim=1)

        # Compute in FP32 so batch prefill and 1-token decode match deterministically
        scores = torch.einsum("nhd,shd->nhs", qh.float(), k_rep.float()) * self.scale
        q_pos = pos[:, None]
        s_pos = pos_all[None, :]
        allowed = s_pos <= q_pos
        if self.window is not None:
            allowed = allowed & ((q_pos - s_pos) < self.window)
        scores = scores.masked_fill(~allowed[:, None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.einsum("nhs,shd->nhd", probs, v_rep.float()).to(q.dtype)
        return ctx.reshape(n, self.num_heads * self.head_dim)


class ReferenceErgoModel(torch.nn.Module):
    """Pure-PyTorch `ErgoModel` matching `vllm/models/ergo/nvidia/model.py` module tree."""

    def __init__(self, config: dict[str, Any], state: dict[str, torch.Tensor], max_passes: int = 4) -> None:
        super().__init__()
        self.cfg_dict = config
        self.dtype = torch.bfloat16
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        eps = config["rms_norm_eps"]
        heads = config["num_attention_heads"]
        kv_heads = config["num_key_value_heads"]
        head_dim = config["head_dim"]

        self.emb_weight = state["tok_embeddings.weight"].float()
        self.norm = _RefRMSNorm(state["norm.weight"], eps)
        self.layers = torch.nn.ModuleList(
            [
                _RefErgoLayer(config, state, lid, heads, kv_heads, head_dim, max_passes)
                for lid in range(config["num_hidden_layers"])
            ]
        )

    def reset_caches(self) -> None:
        for layer in self.layers:
            layer.attention.attn.reset_cache()
            for pa in layer.attention.pass_attns:
                pa.reset_cache()

    def set_positions(self, positions: torch.Tensor) -> None:
        for layer in self.layers:
            layer.attention.attn._current_positions = positions
            for pa in layer.attention.pass_attns:
                pa._current_positions = positions

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.emb_weight[input_ids]


class _RefRMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight.float(), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _RefLinear(torch.nn.Module):
    def __init__(self, weight_out_in: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight_out_in.to(torch.bfloat16), requires_grad=False)
        self.input_size_per_partition = int(weight_out_in.shape[1])
        self.output_size_per_partition = int(weight_out_in.shape[0])
        self.reduce_results = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(x.to(torch.bfloat16), self.weight), None


class _RefResidual(torch.nn.Module):
    def __init__(self, scale: torch.Tensor) -> None:
        super().__init__()
        s = scale.float()
        sig = torch.sigmoid(s)
        self.branch_coefficient = sig
        self.residual_coefficient = torch.where(
            s < 1.0,
            torch.sqrt(1.0 - sig * sig),
            sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s)),
        )


class _RefErgoAttention(torch.nn.Module):
    def __init__(
        self,
        config: dict[str, Any],
        state: dict[str, torch.Tensor],
        lid: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        max_passes: int,
    ) -> None:
        super().__init__()
        p = f"layers.{lid}.attention."
        self.head_dim = head_dim
        self.eps = config["rms_norm_eps"]
        self.wqkv = _RefLinear(state[p + "wqkv.weight"])
        self.wqkv.num_heads = heads
        self.wqkv.num_kv_heads = kv_heads
        self.wo = _RefLinear(state[p + "wo.weight"])
        self.q_size = heads * head_dim
        self.kv_size = kv_heads * head_dim
        self.q_norm = _RefRMSNorm(state[p + "q_norm.weight"], self.eps)
        self.k_norm = _RefRMSNorm(state[p + "k_norm.weight"], self.eps)

        is_local = (lid + 1) % config["global_attention_every_n_layers"] != 0
        window = config["local_attention_window"] if is_local else None
        if is_local:
            inv_freq = 1.0 / (config["rope_theta"] ** (torch.arange(0, head_dim, 2).float() / head_dim))
            pos = torch.arange(config["max_position_embeddings"]).float()
            angles = pos[:, None] * inv_freq[None, :]
            cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1)
            self.rotary_emb = type("RoPE", (), {"cos_sin_cache": cos_sin})()
        else:
            self.rotary_emb = None

        self.attn = ReferenceKVAttention(heads, kv_heads, head_dim, window)
        self.pass_attns = torch.nn.ModuleList(
            [ReferenceKVAttention(heads, kv_heads, head_dim, window) for _ in range(1, max_passes)]
        )

    def _norm_heads(self, heads_t: torch.Tensor, norm: _RefRMSNorm) -> torch.Tensor:
        rows = heads_t.reshape(-1, self.head_dim)
        return norm(rows).to(heads_t.dtype).view(heads_t.shape)

    def _fallback_qkv_rope(self, positions: torch.Tensor, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self._norm_heads(q, self.q_norm)
        k = self._norm_heads(k, self.k_norm)
        cs = self.rotary_emb.cos_sin_cache[positions]
        half = self.head_dim // 2
        cos, sin = cs[:, None, :half], cs[:, None, half:]

        def _rot(t: torch.Tensor, n_h: int) -> torch.Tensor:
            tv = t.view(-1, n_h, self.head_dim).float()
            x0, x1 = tv[..., 0::2], tv[..., 1::2]
            out = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
            return out.flatten(-2).to(t.dtype).reshape(t.shape)

        return _rot(q, self.wqkv.num_heads), _rot(k, self.wqkv.num_kv_heads), v

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.wqkv(x)
        if self.rotary_emb is None:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = self._norm_heads(q, self.q_norm)
            k = self._norm_heads(k, self.k_norm)
        else:
            q, k, v = self._fallback_qkv_rope(positions, qkv)
        out, _ = self.wo(self.attn(q, k, v))
        return out


class _RefMLP(torch.nn.Module):
    def __init__(self, state: dict[str, torch.Tensor], lid: int) -> None:
        super().__init__()
        p = f"layers.{lid}.feed_forward."
        self.up = _RefLinear(state[p + "up.weight"])
        self.down = _RefLinear(state[p + "down.weight"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, _ = self.up(x)
        act = F.relu(u.float()).square().to(u.dtype)
        d, _ = self.down(act)
        return d


class _RefMoE(torch.nn.Module):
    def __init__(self, config: dict[str, Any], state: dict[str, torch.Tensor], lid: int) -> None:
        super().__init__()
        p = f"layers.{lid}.feed_forward."
        self.eps = config["rms_norm_eps"]
        self.top_k = config["num_experts_per_tok"]
        self.routed_scale = config["moe_routed_scaling_factor"]
        self.is_sequence_parallel = False
        self.gate_kernel = torch.nn.Parameter(state[p + "gate_kernel"].t().to(torch.bfloat16), requires_grad=False)
        self.router_bias = state[p + "router_bias"].float()
        self.up_proj = state[p + "up_proj"].to(torch.bfloat16)      # [E, H, I]
        self.down_proj = state[p + "down_proj"].to(torch.bfloat16)  # [E, I, H]
        self.expert_norm_scale = state[p + "expert_output_norm.scale"].float()
        self.shared_up_proj = _RefLinear(state[p + "shared_up_proj"].t().contiguous())
        self.shared_down_proj = _RefLinear(state[p + "shared_down_proj"].t().contiguous())
        self.shared_expert_output_norm = type("NormScale", (), {"scale": state[p + "shared_expert_output_norm.scale"].float()})()
        self.experts = self._run_experts

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        u, _ = self.shared_up_proj(x)
        act = F.relu(u.float()).square().to(u.dtype)
        s, _ = self.shared_down_proj(act)
        return s

    def _run_experts(self, *, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        scores = torch.sigmoid(router_logits.float())
        _, top_idx = torch.topk(scores + self.router_bias, k=self.top_k, dim=-1)
        weights = scores.gather(-1, top_idx)
        weights = (weights / weights.sum(dim=-1, keepdim=True)) * self.routed_scale

        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        for slot in range(self.top_k):
            e_ids = top_idx[:, slot]
            w_slot = weights[:, slot : slot + 1]
            u = torch.bmm(hidden_states[:, None, :].float(), self.up_proj[e_ids].float()).squeeze(1)
            act = F.relu(u).square().to(torch.bfloat16).float()
            d = torch.bmm(act[:, None, :], self.down_proj[e_ids].float()).squeeze(1)
            rms = torch.sqrt(d.square().mean(dim=-1, keepdim=True) + self.eps)
            d_norm = d / rms * self.expert_norm_scale[e_ids]
            out = out + w_slot * d_norm
        return out.to(hidden_states.dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self._shared_expert(x)
        xb = x.to(torch.bfloat16)
        if xb.is_cuda:
            router_logits = torch.mm(xb, self.gate_kernel.t(), out_dtype=torch.float32)
        else:
            router_logits = torch.mm(xb.float(), self.gate_kernel.float().t())
        routed = self._run_experts(hidden_states=x, router_logits=router_logits)
        return routed, shared


class _RefErgoLayer(torch.nn.Module):
    def __init__(
        self,
        config: dict[str, Any],
        state: dict[str, torch.Tensor],
        lid: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        max_passes: int,
    ) -> None:
        super().__init__()
        p = f"layers.{lid}."
        eps = config["rms_norm_eps"]
        self.attention_norm = _RefRMSNorm(state[p + "attention_norm.weight"], eps)
        self.attention = _RefErgoAttention(config, state, lid, heads, kv_heads, head_dim, max_passes)
        self.post_attention_norm = _RefRMSNorm(state[p + "post_attention_norm.weight"], eps)
        self.post_attention_residual = _RefResidual(state[p + "post_attention_residual.scale"])
        self.ffn_norm = _RefRMSNorm(state[p + "ffn_norm.weight"], eps)
        if lid < config["num_dense_blocks"]:
            self.feed_forward: torch.nn.Module = _RefMLP(state, lid)
        else:
            self.feed_forward = _RefMoE(config, state, lid)
        self.post_ffn_norm = _RefRMSNorm(state[p + "post_ffn_norm.weight"], eps)
        self.post_ffn_residual = _RefResidual(state[p + "post_ffn_residual.scale"])

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: _RefRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual, ffn_in = pure_torch_residual_norm(
            self.attention(positions, attention_input),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.eps,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, _RefMoE):
            ffn_out, shared = self.feed_forward(ffn_in)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_out = self.feed_forward(ffn_in)
        return pure_torch_residual_norm(
            ffn_out,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.eps,
            shared=shared,
            shared_scale=shared_scale,
        )


def bind_ref_bundle(model: ReferenceErgoModel, bundle: Any) -> tuple[dict, dict, dict, dict]:
    dev = torch.device("cpu")
    cfg = model.cfg_dict
    entries = {q: ew.to(dev) for q, ew in bundle.entries.items()}
    mixers = {
        q: {lid: mx.to(dev) for lid, mx in mmap.items()}
        for q, mmap in bundle.mixers_by_pass.items()
    }

    def _shard(lid: int, raw: Any) -> ShardedErgoLayerLoRA:
        lay = model.layers[lid]
        is_moe = lid >= cfg["num_dense_blocks"]
        shexp_inter = cfg["shared_intermediate_size"] if is_moe else None
        mlp_inter = cfg["first_dense_intermediate_size"] if not is_moe else None
        return ShardedErgoLayerLoRA(
            raw,
            tp_rank=0,
            tp_size=1,
            total_q_heads=cfg["num_attention_heads"],
            total_kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            local_q_size=lay.attention.q_size,
            local_kv_size=lay.attention.kv_size,
            wo_local_in=lay.attention.q_size,
            shexp_local_inter=shexp_inter,
            mlp_local_inter=mlp_inter,
            device=dev,
            is_moe_layer=is_moe,
        )

    core_loras = {
        q: {lid: _shard(lid, raw) for lid, raw in lmap.items()}
        for q, lmap in bundle.core_lora_by_pass.items()
    }
    coda_loras = {lid: _shard(lid, raw) for lid, raw in bundle.coda_lora.items()}
    return entries, mixers, core_loras, coda_loras


def run_cpu_ref_verification() -> None:
    print("[verify_vllm_ergo_loop] Running pure-PyTorch 8-layer Ergo Gate 0 & Gate 1 verification...")
    state = build_tiny_ergo_state(TINY_ERGO_CONFIG, seed=7)
    model = ReferenceErgoModel(TINY_ERGO_CONFIG, state, max_passes=4)
    # Prompt length 14 > local_attention_window=8 so SWA windowing AND global NoPE (layers 3, 7) both activate!
    prompt_ids = torch.tensor([2, 11, 23, 45, 67, 89, 101, 115, 130, 144, 159, 172, 188, 205], dtype=torch.long)
    decode_ids = torch.tensor([77, 88, 99], dtype=torch.long)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_bundle = make_synthetic_ergo_bundle(
            hidden_size=TINY_ERGO_CONFIG["hidden_size"],
            num_layers=TINY_ERGO_CONFIG["num_hidden_layers"],
            num_attention_heads=TINY_ERGO_CONFIG["num_attention_heads"],
            num_key_value_heads=TINY_ERGO_CONFIG["num_key_value_heads"],
            head_dim=TINY_ERGO_CONFIG["head_dim"],
            num_experts=TINY_ERGO_CONFIG["num_experts"],
            shared_intermediate_size=TINY_ERGO_CONFIG["shared_intermediate_size"],
            core_start=2,
            core_end=6,  # Contains local SWA layers 2, 4, 5 AND global NoPE layer 3!
            passes=3,
            entry_rank=16,
            lora_rank=8,
            lora_scale=2.0,
            zero_gates_and_b=False,
        )
        export_bundle_to_sushi(raw_bundle, tmp_path / "nonzero")
        export_bundle_to_sushi(raw_bundle, tmp_path / "zero", zero=True)

        b_nonzero = load_loop_bundle(tmp_path / "nonzero")
        b_zero = load_loop_bundle(tmp_path / "zero")

    def _run_seq(bundle: Any, depth: int, cd_omega: float = 0.0) -> list[torch.Tensor]:
        model.reset_caches()
        entries, mixers, core_l, coda_l = bind_ref_bundle(model, bundle)
        cfg = ErgoLoopRuntimeConfig(loop_dir="mem", depth=depth, cd_omega=cd_omega, cd_ref="prev")
        outs: list[torch.Tensor] = []

        pos0 = torch.arange(len(prompt_ids), dtype=torch.long)
        model.set_positions(pos0)
        h0 = run_looped_ergo_forward(
            model,
            input_ids=prompt_ids,
            positions=pos0,
            inputs_embeds=None,
            cfg=cfg,
            bundle=bundle,
            depth=depth,
            device_entries=entries,
            device_mixers=mixers,
            device_core_loras=core_l,
            device_coda_loras=coda_l,
            residual_norm_fn=pure_torch_residual_norm,
            qk_norm_rope_fn=None,
        )
        outs.append(h0[-1].float())

        for step_i, tok in enumerate(decode_ids):
            pos_s = torch.tensor([len(prompt_ids) + step_i], dtype=torch.long)
            model.set_positions(pos_s)
            hs = run_looped_ergo_forward(
                model,
                input_ids=tok.view(1),
                positions=pos_s,
                inputs_embeds=None,
                cfg=cfg,
                bundle=bundle,
                depth=depth,
                device_entries=entries,
                device_mixers=mixers,
                device_core_loras=core_l,
                device_coda_loras=coda_l,
                residual_norm_fn=pure_torch_residual_norm,
                qk_norm_rope_fn=None,
            )
            outs.append(hs[-1].float())
        return outs

    stock_outs = _run_seq(b_nonzero, depth=1)
    zero_t2_outs = _run_seq(b_zero, depth=2)
    zero_t3_outs = _run_seq(b_zero, depth=3)

    for step_idx, (s, z2, z3) in enumerate(zip(stock_outs, zero_t2_outs, zero_t3_outs)):
        assert torch.equal(s, z2), f"Gate 0 FAIL at step {step_idx}: T=2(zero) != T=1"
        assert torch.equal(s, z3), f"Gate 0 FAIL at step {step_idx}: T=3(zero) != T=1"
    print("  [PASS] Gate 0: T=1 == T=2(zero) == T=3(zero) BIT-FOR-BIT across SWA-8 + Global-NoPE prefill & decode!")

    # Gate 1: Full-sequence prefill vs prefill + 1-token decode parity at T=3 with open gates + LoRAs + LoopCD
    open_decode_outs = _run_seq(b_nonzero, depth=3, cd_omega=0.25)
    model.reset_caches()
    entries, mixers, core_l, coda_l = bind_ref_bundle(model, b_nonzero)
    cfg_open = ErgoLoopRuntimeConfig(loop_dir="mem", depth=3, cd_omega=0.25, cd_ref="prev")
    full_ids = torch.cat([prompt_ids, decode_ids], dim=0)
    full_pos = torch.arange(len(full_ids), dtype=torch.long)
    model.set_positions(full_pos)
    full_h = run_looped_ergo_forward(
        model,
        input_ids=full_ids,
        positions=full_pos,
        inputs_embeds=None,
        cfg=cfg_open,
        bundle=b_nonzero,
        depth=3,
        device_entries=entries,
        device_mixers=mixers,
        device_core_loras=core_l,
        device_coda_loras=coda_l,
        residual_norm_fn=pure_torch_residual_norm,
        qk_norm_rope_fn=None,
    ).float()

    max_diff = 0.0
    for idx, dec_vec in enumerate(open_decode_outs):
        ref_vec = full_h[len(prompt_ids) - 1 + idx]
        diff = (dec_vec - ref_vec).abs().max().item()
        max_diff = max(max_diff, diff)
        assert diff < 5e-2, f"Gate 1 prefill-vs-decode mismatch at step {idx}: {diff}"
    delta_vs_stock = (open_decode_outs[-1] - stock_outs[-1]).abs().max().item()
    assert delta_vs_stock > 1e-3, "Expected open-gate + LoRA + LoopCD output to move away from stock"
    print(
        f"  [PASS] Gate 1: T=3 (5-site LoRA + WorkspaceEntry + LoopCD=0.25) prefill == decode "
        f"(max bf16 diff={max_diff:.5f}, delta vs stock={delta_vs_stock:.4f})!"
    )


def _run_vllm_worker_probe(
    model_path: str,
    tp: int,
    env_overrides: dict[str, str],
    max_model_len: int,
    max_tokens: int,
    *,
    is_tiny: bool = False,
    enforce_eager: bool = False,
    expected_depth: Optional[int] = None,
) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'vllm_ergo_loop'}:{env.get('PYTHONPATH', '')}"
    for k in list(env.keys()):
        if k.startswith(("ERGO_LOOP_", "VLLM_LOOPED_")):
            del env[k]
    env.update(env_overrides)

    code = """
import json, sys, time
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
import vllm_ergo_loop
vllm_ergo_loop.register()

model_path = sys.argv[1]
tp = int(sys.argv[2])
max_len = int(sys.argv[3])
max_toks = int(sys.argv[4])
is_tiny = sys.argv[5] == "1"
enforce_eager = sys.argv[6] == "1"
expected_depth = None if sys.argv[7] == "none" else int(sys.argv[7])

kw = dict(
    model=model_path,
    tensor_parallel_size=tp,
    enable_expert_parallel=(tp > 1),
    max_model_len=max_len,
    gpu_memory_utilization=0.88,
    enforce_eager=enforce_eager,
    worker_extension_cls="vllm_ergo_loop.worker_ext.LoopedErgoWorkerExtension",
)
if is_tiny:
    kw["skip_tokenizer_init"] = True
    kw["moe_backend"] = "triton"
    prompts = [
        TokensPrompt(prompt_token_ids=[2, 11, 23, 45, 67, 89, 101, 115, 130, 144, 159, 172]),
        TokensPrompt(prompt_token_ids=[2, 5, 19, 33, 41, 58, 72, 91, 108, 121, 139, 155, 199, 211]),
    ]
else:
    prompts = [
        "Write an iterative Tarjan strongly connected components implementation in Python.",
        "Explain why sliding-window attention and global NoPE layers complement each other at 1M context.",
        "Implement a lock-free ring buffer index calculation and prove wraparound safety.",
    ]

llm = LLM(**kw)
worker_status = llm.collective_rpc("get_loop_status")
if expected_depth is not None:
    for rank_idx, st in enumerate(worker_status):
        if not st.get("is_looped_model") or not st.get("bound") or int(st.get("depth", -1)) != expected_depth:
            raise RuntimeError(f"Worker rank {rank_idx} loop status mismatch: {st} (expected depth={expected_depth})")

sp = SamplingParams(temperature=0.0, max_tokens=max_toks, logprobs=1)
t0 = time.perf_counter()
outs = llm.generate(prompts, sp)
dt = time.perf_counter() - t0
total_toks = sum(len(o.outputs[0].token_ids) for o in outs)
res = {
    "tok_per_s": total_toks / max(dt, 1e-6),
    "worker_status": worker_status,
    "token_ids": [list(o.outputs[0].token_ids) for o in outs],
    "top_logprobs": [
        [float(list(step.values())[0].logprob) for step in (o.outputs[0].logprobs or [])]
        for o in outs
    ],
}
print("VLLM_PROBE_JSON:" + json.dumps(res), flush=True)
"""
    exp_str = "none" if expected_depth is None else str(expected_depth)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            model_path,
            str(tp),
            str(max_model_len),
            str(max_tokens),
            "1" if is_tiny else "0",
            "1" if enforce_eager else "0",
            exp_str,
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("VLLM_PROBE_JSON:"):
            return json.loads(line[len("VLLM_PROBE_JSON:") :])
    raise RuntimeError(f"Probe produced no JSON output.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def run_tiny_vllm_verification() -> None:
    print("[verify_vllm_ergo_loop] Running live CUDA vLLM tiny-Ergo verification...")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ckpt_dir = root / "tiny-ergo"
        state = build_tiny_ergo_state(TINY_ERGO_CONFIG, seed=0)
        write_tiny_ergo_checkpoint(ckpt_dir, TINY_ERGO_CONFIG, state)

        bundle = make_synthetic_ergo_bundle(
            hidden_size=TINY_ERGO_CONFIG["hidden_size"],
            num_layers=TINY_ERGO_CONFIG["num_hidden_layers"],
            num_attention_heads=TINY_ERGO_CONFIG["num_attention_heads"],
            num_key_value_heads=TINY_ERGO_CONFIG["num_key_value_heads"],
            head_dim=TINY_ERGO_CONFIG["head_dim"],
            num_experts=TINY_ERGO_CONFIG["num_experts"],
            shared_intermediate_size=TINY_ERGO_CONFIG["shared_intermediate_size"],
            core_start=2,
            core_end=6,
            passes=2,
            entry_rank=16,
            lora_rank=8,
            zero_gates_and_b=False,
        )
        export_bundle_to_sushi(bundle, root / "export-open")
        export_bundle_to_sushi(bundle, root / "export-zero", zero=True)

        stock = _run_vllm_worker_probe(
            str(ckpt_dir), 1, {}, 128, 12, is_tiny=True, enforce_eager=True
        )
        t1 = _run_vllm_worker_probe(
            str(ckpt_dir),
            1,
            {"ERGO_LOOP_DIR": str(root / "export-open"), "ERGO_LOOP_DEPTH": "1"},
            128,
            12,
            is_tiny=True,
            enforce_eager=True,
            expected_depth=1,
        )
        t2_zero_eager = _run_vllm_worker_probe(
            str(ckpt_dir),
            1,
            {"ERGO_LOOP_DIR": str(root / "export-zero"), "ERGO_LOOP_DEPTH": "2"},
            128,
            12,
            is_tiny=True,
            enforce_eager=True,
            expected_depth=2,
        )
        t2_zero_graph = _run_vllm_worker_probe(
            str(ckpt_dir),
            1,
            {"ERGO_LOOP_DIR": str(root / "export-zero"), "ERGO_LOOP_DEPTH": "2"},
            128,
            12,
            is_tiny=True,
            enforce_eager=False,
            expected_depth=2,
        )
        t2_open_cd = _run_vllm_worker_probe(
            str(ckpt_dir),
            1,
            {
                "ERGO_LOOP_DIR": str(root / "export-open"),
                "ERGO_LOOP_DEPTH": "2",
                "ERGO_LOOP_CD_OMEGA": "0.25",
            },
            128,
            12,
            is_tiny=True,
            enforce_eager=False,
            expected_depth=2,
        )

        assert stock["token_ids"] == t1["token_ids"], (
            f"T=1 token mismatch: {stock['token_ids']} vs {t1['token_ids']}"
        )
        assert stock["token_ids"] == t2_zero_eager["token_ids"], (
            f"T=2(zero, eager) token mismatch: {stock['token_ids']} vs {t2_zero_eager['token_ids']}"
        )
        assert stock["token_ids"] == t2_zero_graph["token_ids"], (
            f"T=2(zero, compile+cudagraph) token mismatch: {stock['token_ids']} vs {t2_zero_graph['token_ids']}"
        )
        assert t2_open_cd["top_logprobs"] != stock["top_logprobs"], (
            "Expected T=2(open + LoopCD=0.25) logprobs to diverge from stock"
        )
        print(
            "  [PASS] Live vLLM Gate 0 & Gate 1: stock == T=1 == T=2(zero, eager & compiled/CUDA-graphed), "
            "and T=2(open + LoopCD=0.25) verified!"
        )


def run_quant_gate0_verification(model: str, adapter: str, tp: int, max_len: int, max_tokens: int) -> None:
    print(f"[verify_vllm_ergo_loop] Running Gate 0 on quantized Ergo checkpoint: {model} (TP={tp})...")
    t0 = time.time()
    arm_t1 = _run_vllm_worker_probe(
        model,
        tp,
        {"ERGO_LOOP_DIR": adapter, "ERGO_LOOP_DEPTH": "1"},
        max_len,
        max_tokens,
        is_tiny=False,
        enforce_eager=False,
        expected_depth=1,
    )
    arm_t2_zero = _run_vllm_worker_probe(
        model,
        tp,
        {"ERGO_LOOP_DIR": adapter, "ERGO_LOOP_DEPTH": "2", "ERGO_LOOP_ZERO": "1"},
        max_len,
        max_tokens,
        is_tiny=False,
        enforce_eager=False,
        expected_depth=2,
    )
    matches = sum(a == b for a, b in zip(arm_t1["token_ids"], arm_t2_zero["token_ids"]))
    total = len(arm_t1["token_ids"])
    diffs = [
        abs(x - y)
        for lps1, lps2 in zip(arm_t1["top_logprobs"], arm_t2_zero["top_logprobs"])
        for x, y in zip(lps1, lps2)
    ]
    if total == 0 or not diffs:
        raise SystemExit("Gate 0 FAILED: probe returned zero generated tokens or logprobs")
    max_lp_diff = max(diffs)
    print(
        f"  Prompts exact greedy match : {matches}/{total}\n"
        f"  Max step top-1 logprob diff: {max_lp_diff:.6f}\n"
        f"  Throughput T=1             : {arm_t1['tok_per_s']:.2f} tok/s\n"
        f"  Throughput T=2 (zero-gate) : {arm_t2_zero['tok_per_s']:.2f} tok/s\n"
        f"  Elapsed                    : {time.time() - t0:.1f}s"
    )
    if matches != total:
        raise SystemExit(f"Gate 0 FAILED: greedy token mismatch ({matches}/{total} prompts matched)")
    if max_lp_diff > 5e-2:
        raise SystemExit(f"Gate 0 FAILED: max logprob diff {max_lp_diff:.6f} > 0.05")
    print("  [PASS] Quantized Ergo Gate 0 verified!")


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("cpu-ref", "tiny-vllm", "quant"), default="cpu-ref")
    ap.add_argument("--model", help="HF repo ID or local path for --mode quant")
    ap.add_argument("--adapter", default="zero", help="Adapter path or 'zero' for --mode quant")
    ap.add_argument("--tp", type=int, default=4, help="Tensor parallel size for --mode quant")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=32)
    args = ap.parse_args(argv)

    if args.mode == "cpu-ref":
        run_cpu_ref_verification()
    elif args.mode == "tiny-vllm":
        run_tiny_vllm_verification()
    else:
        if not args.model:
            ap.error("--model <repo_or_path> is required for --mode quant")
        run_quant_gate0_verification(
            args.model, args.adapter, args.tp, args.max_model_len, args.max_tokens
        )


if __name__ == "__main__":
    main()
