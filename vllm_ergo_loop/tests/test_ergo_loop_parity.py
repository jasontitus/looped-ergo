"""Comprehensive unit & architectural parity tests for Looped Amazon Ergo (`vllm_ergo_loop`)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as save_safetensors

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "vllm_ergo_loop"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from export_sushi_ergo import (  # noqa: E402
    check_sushi_ergo_export,
    export_bundle_to_sushi,
    make_synthetic_ergo_bundle,
)
from verify_vllm_ergo_loop import (  # noqa: E402
    TINY_ERGO_CONFIG,
    ReferenceErgoModel,
    bind_ref_bundle,
    build_tiny_ergo_state,
    pure_torch_residual_norm,
)
from vllm_ergo_loop.config import ErgoLoopRuntimeConfig  # noqa: E402
from vllm_ergo_loop.math_ops import (  # noqa: E402
    ENTRY_EPS,
    compute_thinking_token_mask,
    entry_apply,
    load_loop_bundle,
    loop_cd,
    lora_delta,
    pad_and_slice_column,
    pad_and_slice_row,
    shard_ergo_qkv_lora,
)
from vllm_ergo_loop.modeling import (  # noqa: E402
    _copy_attn_kv_scales,
    run_looped_ergo_forward,
)


def _fp64_entry_ref(
    anchor: np.ndarray,
    s: np.ndarray,
    gs: np.ndarray,
    gm: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """FP64 reference matching `sushi_ergo_loop/ergo_loop.zig:entryReference`."""
    af = anchor.astype(np.float64)
    sf = s.astype(np.float64)
    rms_a = np.sqrt(np.mean(af * af, axis=-1, keepdims=True) + ENTRY_EPS)
    rms_s = np.sqrt(np.mean(sf * sf, axis=-1, keepdims=True) + ENTRY_EPS)
    ns = sf / rms_s
    na = af / rms_a
    rms_ns = np.sqrt(np.mean(ns * ns, axis=-1, keepdims=True) + ENTRY_EPS)
    s_hat = ns * (rms_a / rms_ns)
    delta = (np.concatenate([ns, na], axis=-1) @ a.astype(np.float64)) @ b.astype(np.float64)
    out = af + np.tanh(gs.astype(np.float64)) * (s_hat - af) + gm.astype(np.float64) * delta
    return out.astype(np.float32)


def test_entry_apply_fp32_parity_and_zero_gate_bitwise():
    rng = np.random.default_rng(42)
    n_tok, dim, rank = 9, 256, 32
    anchor_np = rng.standard_normal((n_tok, dim)).astype(np.float32)
    s_np = rng.standard_normal((n_tok, dim)).astype(np.float32)
    gs_np = (0.08 * rng.standard_normal((1, dim))).astype(np.float32)
    gm_np = (0.08 * rng.standard_normal((1, dim))).astype(np.float32)
    a_np = (0.03 * rng.standard_normal((2 * dim, rank))).astype(np.float32)
    b_np = (0.03 * rng.standard_normal((rank, dim))).astype(np.float32)

    out_pt = entry_apply(
        torch.from_numpy(anchor_np),
        torch.from_numpy(s_np),
        torch.from_numpy(gs_np),
        torch.from_numpy(gm_np),
        torch.from_numpy(a_np),
        torch.from_numpy(b_np),
    )
    out_ref = _fp64_entry_ref(anchor_np, s_np, gs_np, gm_np, a_np, b_np)
    assert np.max(np.abs(out_pt.numpy() - out_ref)) < 2e-6

    # Zero gates must return anchor bit-for-bit on both FP32 and BF16 inputs
    for dt in (torch.float32, torch.bfloat16):
        anc = torch.from_numpy(anchor_np).to(dt)
        st = torch.from_numpy(s_np).to(dt)
        z_out = entry_apply(
            anc,
            st,
            torch.zeros((1, dim), dtype=torch.float32),
            torch.zeros((1, dim), dtype=torch.float32),
            torch.from_numpy(a_np),
            torch.from_numpy(b_np),
            zero_short_circuit=True,
        )
        assert torch.equal(z_out, anc)


def test_loop_cd_float_and_cuda_graph_buffer_zero_ulp_and_thinking_spans():
    torch.manual_seed(17)
    final = torch.randn(10, 128, dtype=torch.float32)
    ref = torch.randn(10, 128, dtype=torch.float32)

    # Both Python 0.0 and CUDA-graph 0.0 tensor buffer must be 0-ULP bitwise identical to `final`
    assert torch.equal(loop_cd(final, ref, 0.0), final)
    assert torch.equal(loop_cd(final, ref, torch.tensor([0.0], dtype=torch.float32)), final)

    # Float vs tensor omega parity
    out_f = loop_cd(final, ref, 0.3)
    out_t = loop_cd(final, ref, torch.tensor([0.3], dtype=torch.float32))
    assert torch.allclose(out_f, out_t, atol=1e-7)

    # RMS preservation check
    rms_final = torch.sqrt(final.square().mean(dim=-1) + ENTRY_EPS)
    rms_out = torch.sqrt(out_f.square().mean(dim=-1) + ENTRY_EPS)
    assert torch.allclose(rms_final, rms_out, rtol=1e-5, atol=1e-6)

    # Packed-batch `<think>...</think>` mask with boundary reset at positions == 0
    # Seq 1: [BOS=2, <think>=10, 50, 51, </think>=11, 60]
    # Seq 2: [<think>=10, 70] -> Seq 3 starts at pos=0 without </think>: [BOS=2, 80]
    ids = torch.tensor([2, 10, 50, 51, 11, 60, 10, 70, 2, 80])
    pos = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 0, 1])
    mask = compute_thinking_token_mask(ids, 10, 11, positions=pos)
    assert mask.tolist() == [False, True, True, True, False, False, True, True, False, False]

    gated = loop_cd(final, ref, torch.tensor([0.3]), thinking_mask=mask)
    assert torch.equal(gated[0], final[0])
    assert not torch.equal(gated[1], final[1])
    assert torch.equal(gated[4], final[4])
    assert torch.equal(gated[8], final[8])


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16])
def test_ergo_qkv_lora_sharding_across_tp_including_kv_replication(tp_size: int):
    """Verify Ergo's 64Q / 8KV GQA sharding across TP=1..16 (TP=16 replicates KV heads 2x)."""
    torch.manual_seed(23 + tp_size)
    n_tok, hidden, r = 5, 128, 8
    total_q_heads, total_kv_heads, head_dim = 64, 8, 16
    total_q = total_q_heads * head_dim
    total_kv = total_kv_heads * head_dim
    local_q_heads = total_q_heads // tp_size
    local_kv_heads = max(1, total_kv_heads // tp_size)
    local_q = local_q_heads * head_dim
    local_kv = local_kv_heads * head_dim
    scale = 2.0

    x = torch.randn(n_tok, hidden, dtype=torch.bfloat16)
    a_qkv = torch.randn(hidden, r) * 0.05
    b_qkv = torch.randn(r, total_q + 2 * total_kv) * 0.05
    a_q, b_q = torch.randn(hidden, r) * 0.05, torch.randn(r, total_q) * 0.05
    a_k, b_k = torch.randn(hidden, r) * 0.05, torch.randn(r, total_kv) * 0.05
    a_v, b_v = torch.randn(hidden, r) * 0.05, torch.randn(r, total_kv) * 0.05

    # Full unsharded reference in FP32
    full_qkv = lora_delta(x, a_qkv, b_qkv, scale, torch.float32)
    full_q = full_qkv[:, :total_q] + lora_delta(x, a_q, b_q, scale, torch.float32)
    full_k = full_qkv[:, total_q : total_q + total_kv] + lora_delta(x, a_k, b_k, scale, torch.float32)
    full_v = full_qkv[:, total_q + total_kv :] + lora_delta(x, a_v, b_v, scale, torch.float32)

    q_parts, k_by_kv_rank, v_by_kv_rank = [], {}, {}
    replicas = max(1, tp_size // total_kv_heads)
    for rk in range(tp_size):
        slices = shard_ergo_qkv_lora(
            wqkv=(a_qkv, b_qkv, scale),
            wq=(a_q, b_q, scale),
            wk=(a_k, b_k, scale),
            wv=(a_v, b_v, scale),
            wkv=None,
            tp_rank=rk,
            tp_size=tp_size,
            total_q_heads=total_q_heads,
            total_kv_heads=total_kv_heads,
            head_dim=head_dim,
            local_q_size=local_q,
            local_kv_size=local_kv,
        )
        local_out = torch.zeros((n_tok, local_q + 2 * local_kv), dtype=torch.float32)
        for s, e, a_s, b_s, sc in slices:
            local_out[:, s:e] += lora_delta(x, a_s, b_s, sc, torch.float32)
        q_parts.append(local_out[:, :local_q])
        kv_rk = rk // replicas
        local_k = local_out[:, local_q : local_q + local_kv]
        local_v = local_out[:, local_q + local_kv :]
        if kv_rk in k_by_kv_rank:
            # Replicated KV ranks at TP=16 must receive identical K/V deltas
            assert torch.allclose(k_by_kv_rank[kv_rk], local_k, atol=1e-6)
            assert torch.allclose(v_by_kv_rank[kv_rk], local_v, atol=1e-6)
        else:
            k_by_kv_rank[kv_rk] = local_k
            v_by_kv_rank[kv_rk] = local_v

    rebuilt_q = torch.cat(q_parts, dim=-1)
    rebuilt_k = torch.cat([k_by_kv_rank[i] for i in sorted(k_by_kv_rank)], dim=-1)
    rebuilt_v = torch.cat([v_by_kv_rank[i] for i in sorted(v_by_kv_rank)], dim=-1)
    assert torch.allclose(rebuilt_q, full_q, atol=1e-6)
    assert torch.allclose(rebuilt_k, full_k, atol=1e-6)
    assert torch.allclose(rebuilt_v, full_v, atol=1e-6)


def test_ergo_relu2_shared_expert_and_rank_allreduce_tp4_parity():
    """Verify non-gated ReLU² shared_up_proj + shared_down_proj with rank-r FP32 TP all-reduce."""
    torch.manual_seed(31)
    n_tok, hidden, inter, r = 6, 256, 300, 12
    tp_size = 4
    inter_local = 128  # Simulates 128-aligned quantized partition (4 * 128 = 512 > 300)
    scale = 2.0

    x = torch.randn(n_tok, hidden, dtype=torch.bfloat16)
    w_up = torch.randn(inter, hidden, dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.05
    a_up, b_up = torch.randn(hidden, r) * 0.05, torch.randn(r, inter) * 0.05
    a_dn, b_dn = torch.randn(inter, r) * 0.05, torch.randn(r, hidden) * 0.05

    # TP=1 reference
    up_1 = torch.nn.functional.linear(x, w_up) + lora_delta(x, a_up, b_up, scale, torch.bfloat16)
    act_1 = torch.nn.functional.relu(up_1.float()).square().to(torch.bfloat16)
    dn_base_1 = torch.nn.functional.linear(act_1, w_dn)
    dn_lora_1 = lora_delta(act_1, a_dn, b_dn, scale, torch.bfloat16)
    out_1 = dn_base_1 + dn_lora_1

    # TP=4 sharded + padded
    w_up_pad = torch.cat([w_up, w_up.new_zeros((tp_size * inter_local - inter, hidden))], dim=0)
    w_dn_pad = torch.cat([w_dn, w_dn.new_zeros((hidden, tp_size * inter_local - inter))], dim=1)

    acts_local, mids_lora, base_partials = [], [], []
    for rk in range(tp_size):
        s0, s1 = rk * inter_local, (rk + 1) * inter_local
        b_up_s = pad_and_slice_column(b_up, rk, tp_size, inter_local)
        a_dn_s = pad_and_slice_row(a_dn, rk, tp_size, inter_local)
        up_s = torch.nn.functional.linear(x, w_up_pad[s0:s1]) + lora_delta(x, a_up, b_up_s, scale, torch.bfloat16)
        act_s = torch.nn.functional.relu(up_s.float()).square().to(torch.bfloat16)
        acts_local.append((act_s, a_dn_s))
        mids_lora.append(act_s.float() @ a_dn_s)
        base_partials.append(torch.nn.functional.linear(act_s, w_dn_pad[:, s0:s1]).float())

    mid_sum = sum(mids_lora)
    dn_lora_tp4 = lora_delta(
        acts_local[0][0],
        acts_local[0][1],
        b_dn,
        scale,
        torch.bfloat16,
        tp_all_reduce_fn=lambda _m: mid_sum,
    )
    out_tp4 = sum(base_partials).to(torch.bfloat16) + dn_lora_tp4

    # Single-rounded rank-r all-reduce gives exact BF16 match on the LoRA delta!
    assert torch.equal(dn_lora_tp4, dn_lora_1)
    rel = (out_tp4.float() - out_1.float()).abs().max().item() / out_1.float().abs().max().item()
    assert rel < 1e-2


def test_end_to_end_ergo_swa_nope_kv_isolation_and_dspark_aux_states(tmp_path: Path):
    """Verify Gate 0 bitwise identity, KV cache clobber negative test, Gate 1 decode parity,
    and Eagle3/DSpark `aux_hidden_state_layers` across Prelude + Core + Coda.
    """
    state = build_tiny_ergo_state(TINY_ERGO_CONFIG, seed=11)
    model = ReferenceErgoModel(TINY_ERGO_CONFIG, state, max_passes=4)
    # Request DSpark/Eagle3 aux states in Prelude (1), Core (3), and Coda (6)
    model.aux_hidden_state_layers = (1, 3, 6)

    prompt_ids = torch.tensor([2, 14, 29, 44, 61, 78, 95, 112, 127, 149, 166, 183, 201], dtype=torch.long)
    decode_ids = torch.tensor([55, 66, 77], dtype=torch.long)

    bundle_open = make_synthetic_ergo_bundle(
        hidden_size=TINY_ERGO_CONFIG["hidden_size"],
        num_layers=TINY_ERGO_CONFIG["num_hidden_layers"],
        num_attention_heads=TINY_ERGO_CONFIG["num_attention_heads"],
        num_key_value_heads=TINY_ERGO_CONFIG["num_key_value_heads"],
        head_dim=TINY_ERGO_CONFIG["head_dim"],
        num_experts=TINY_ERGO_CONFIG["num_experts"],
        shared_intermediate_size=TINY_ERGO_CONFIG["shared_intermediate_size"],
        core_start=2,
        core_end=6,  # Layers 2, 4, 5 are SWA-8; Layer 3 is Global NoPE!
        passes=3,
        entry_rank=16,
        lora_rank=8,
        zero_gates_and_b=False,
    )
    export_bundle_to_sushi(bundle_open, tmp_path / "open")
    export_bundle_to_sushi(bundle_open, tmp_path / "zero", zero=True)

    b_open = load_loop_bundle(tmp_path / "open")
    b_zero = load_loop_bundle(tmp_path / "zero")

    def _exec_steps(bundle, depth: int, cd_omega: float = 0.0):
        model.reset_caches()
        entries, mixers, core_l, coda_l = bind_ref_bundle(model, bundle)
        cfg = ErgoLoopRuntimeConfig(loop_dir="mem", depth=depth, cd_omega=cd_omega, cd_ref="prev")
        step_h, step_aux = [], []

        pos0 = torch.arange(len(prompt_ids), dtype=torch.long)
        model.set_positions(pos0)
        h0, aux0 = run_looped_ergo_forward(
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
        assert len(aux0) == 3, f"Expected 3 DSpark aux states, got {len(aux0)}"
        step_h.append(h0[-1].float())
        step_aux.append([a[-1].float() for a in aux0])

        for i, tok in enumerate(decode_ids):
            ps = torch.tensor([len(prompt_ids) + i], dtype=torch.long)
            model.set_positions(ps)
            hs, auxs = run_looped_ergo_forward(
                model,
                input_ids=tok.view(1),
                positions=ps,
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
            assert len(auxs) == 3
            step_h.append(hs[-1].float())
            step_aux.append([a[-1].float() for a in auxs])
        return step_h, step_aux

    h_t1, aux_t1 = _exec_steps(b_open, depth=1)
    h_t3_zero, aux_t3_zero = _exec_steps(b_zero, depth=3)

    for s_idx in range(len(h_t1)):
        assert torch.equal(h_t1[s_idx], h_t3_zero[s_idx])
        for a1, az in zip(aux_t1[s_idx], aux_t3_zero[s_idx]):
            assert torch.equal(a1, az)

    # Open-gate T=3 must leave Prelude aux[0] (L1) identical to T=1, while refining Core aux[1] (L3) & Coda aux[2] (L6)!
    h_t3_open, aux_t3_open = _exec_steps(b_open, depth=3, cd_omega=0.2)
    assert torch.equal(aux_t3_open[0][0], aux_t1[0][0])
    assert not torch.equal(aux_t3_open[0][1], aux_t1[0][1])
    assert not torch.equal(aux_t3_open[0][2], aux_t1[0][2])
    assert not torch.equal(h_t3_open[-1], h_t1[-1])

    # Negative proof: if pass 1 aliased pass 0's KV cache on open gates, decode step 1 corrupts history!
    for lid in range(2, 6):
        model.layers[lid].attention.pass_attns[0] = model.layers[lid].attention.attn
    h_aliased, _ = _exec_steps(b_open, depth=2, cd_omega=0.0)
    # Restore distinct per-pass caches and compare against clean T=2 decode
    model_clean = ReferenceErgoModel(TINY_ERGO_CONFIG, state, max_passes=4)
    model_clean.aux_hidden_state_layers = (1, 3, 6)
    model = model_clean
    h_clean, _ = _exec_steps(b_open, depth=2, cd_omega=0.0)
    assert not torch.allclose(h_aliased[-1], h_clean[-1], atol=1e-4), (
        "Aliased KV cache must diverge during multi-step decode when pass 1 overwrites pass 0 KV"
    )


def test_all_four_checkpoint_formats_and_tamper_guards(tmp_path: Path):
    # 1. Synthetic 'zero' format
    bz = load_loop_bundle("zero", hidden_size=128, num_layers=8, num_dense_blocks=1, target_depth=3)
    assert bz.format_name == "synthetic-zero"
    assert bz.core_start == 4 and bz.core_end == 6
    assert bz.passes == 3 and bz.entry_for_pass(2).is_zero

    # 2. sushi-ergo-loop-v1 export + SHA-256 tamper detection
    b_syn = make_synthetic_ergo_bundle(
        hidden_size=64,
        num_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        shared_intermediate_size=64,
        core_start=2,
        core_end=4,
        passes=3,
        entry_rank=8,
        lora_rank=4,
        zero_gates_and_b=False,
    )
    sushi_dir = tmp_path / "sushi-exp"
    export_bundle_to_sushi(b_syn, sushi_dir)
    check_sushi_ergo_export(sushi_dir)
    b_loaded = load_loop_bundle(sushi_dir)
    assert b_loaded.passes == 3 and b_loaded.core_start == 2 and b_loaded.core_end == 4
    assert sorted(b_loaded.coda_lora.keys()) == [4, 5, 6, 7]

    # Tamper with entry.safetensors -> must fail checksum check
    bad_dir = tmp_path / "sushi-bad"
    export_bundle_to_sushi(b_syn, bad_dir)
    ep = bad_dir / "entry.safetensors"
    raw = bytearray(ep.read_bytes())
    raw[-1] ^= 0xFF
    ep.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        check_sushi_ergo_export(bad_dir)

    # 3. kforge trainer `loop_config.json` + `loop.safetensors` (`separate` mode)
    tr_dir = tmp_path / "trainer-sep"
    tr_dir.mkdir()
    tr_tensors = {
        "loop.entry.p1.gs": torch.zeros((1, 64), dtype=torch.float32),
        "loop.entry.p1.gm": torch.ones((1, 64), dtype=torch.float32) * 0.1,
        "loop.entry.p1.a": torch.randn(128, 8, dtype=torch.float32) * 0.02,
        "loop.entry.p1.b": torch.randn(8, 64, dtype=torch.float32) * 0.02,
        "loop.p1.blocks.2.attention.wqkv.lora_a": torch.randn(64, 4, dtype=torch.float32),
        "loop.p1.blocks.2.attention.wqkv.lora_b": torch.randn(4, 128, dtype=torch.float32),
        "loop.coda.blocks.4.feed_forward.shared_up_proj.lora_a": torch.randn(64, 4, dtype=torch.float32),
        "loop.coda.blocks.4.feed_forward.shared_up_proj.lora_b": torch.randn(4, 64, dtype=torch.float32),
    }
    save_safetensors(tr_tensors, str(tr_dir / "loop.safetensors"))
    loop_sha = hashlib.sha256((tr_dir / "loop.safetensors").read_bytes()).hexdigest()
    (tr_dir / "loop_config.json").write_text(
        json.dumps({
            "format": "exl3-mlx-ergo-loop-v1",
            "loop_sha256": loop_sha,
            "spec": {
                "core_start": 2,
                "core_end": 4,
                "passes": 2,
                "lora_mode": "separate",
                "entry_rank": 8,
                "lora_rank": 4,
            },
            "training": {"cfg": {"scale": 2.0, "control": False}},
        })
    )
    b_tr = load_loop_bundle(tr_dir)
    assert b_tr.core_lora_for_pass(1)[2].wqkv is not None
    assert b_tr.coda_lora[4].shexp_up is not None

    # 4. loopedqwen-style single-file `ckpt.safetensors` + `ckpt.json` with CrossPassMixer & pass gates
    lq_st = tmp_path / "ckpt_200.safetensors"
    lq_js = tmp_path / "ckpt_200.json"
    lq_tensors = {
        "workspace_entry.norm_s.weight": torch.ones(64, dtype=torch.float32) * 1.05,
        "workspace_entry.norm_a.weight": torch.ones(64, dtype=torch.float32) * 0.95,
        "workspace_entry.entry_a": torch.randn(8, 128, dtype=torch.float32) * 0.02,
        "workspace_entry.entry_b": torch.randn(64, 8, dtype=torch.float32) * 0.02,
        "workspace_entry.g_state_base": torch.full((64,), 0.1, dtype=torch.float32),
        "workspace_entry.g_mix_base": torch.full((64,), 0.05, dtype=torch.float32),
        "workspace_entry.g_state_pass": torch.zeros((2, 64), dtype=torch.float32),
        "workspace_entry.g_state_rem": torch.zeros((2, 64), dtype=torch.float32),
        "workspace_entry.g_mix_pass": torch.zeros((2, 64), dtype=torch.float32),
        "workspace_entry.g_mix_rem": torch.zeros((2, 64), dtype=torch.float32),
        "core_steps.0.mixer.norm.weight": torch.ones(64, dtype=torch.float32),
        "core_steps.0.mixer.mix_a": torch.randn(8, 64, dtype=torch.float32) * 0.02,
        "core_steps.0.mixer.mix_b": torch.randn(64, 8, dtype=torch.float32) * 0.02,
        "core_steps.0.mixer.gamma": torch.full((64,), 0.04, dtype=torch.float32),
        "core_steps.0.mixer.delta_kappa": torch.full((64,), 0.01, dtype=torch.float32),
        "core_steps.0.layer.attention.wo.lora_a": torch.randn(4, 64, dtype=torch.float32),
        "core_steps.0.layer.attention.wo.lora_b": torch.randn(64, 4, dtype=torch.float32),
        "core_steps.0.layer.attention.wo.g_base": torch.tensor([0.5], dtype=torch.float32),
        "coda.0.feed_forward.gate_kernel.lora_a": torch.randn(4, 64, dtype=torch.float32),
        "coda.0.feed_forward.gate_kernel.lora_b": torch.randn(8, 4, dtype=torch.float32),
    }
    save_safetensors(lq_tensors, str(lq_st))
    lq_js.write_text(
        json.dumps({
            "T_max": 3,
            "loop_config": {
                "core_start": 2,
                "core_end": 4,
                "num_passes": 3,
                "lora_rank": 4,
                "lora_alpha": 8.0,
            },
        })
    )
    b_lq = load_loop_bundle(lq_st)
    assert b_lq.mixers_for_pass(1)[2].is_zero is False
    assert b_lq.core_lora_for_pass(1)[2].wo is not None
    assert abs(b_lq.core_lora_for_pass(1)[2].wo[2] - 1.0) < 1e-6  # (8/4) * 0.5 == 1.0
    assert b_lq.coda_lora[4].router is not None


def test_lazy_plugin_parent_safety_and_kv_scale_mirroring(monkeypatch: pytest.MonkeyPatch):
    """Verify `register()` does NOT eagerly import `vllm.models.ergo.nvidia.model` in parent
    processes, and `_copy_attn_kv_scales` mirrors calibrated FP8 KV scales onto `pass_attns`.
    """
    import vllm_ergo_loop

    # Verify KV scale mirroring helper
    src = torch.nn.Module()
    src.k_scale = torch.nn.Parameter(torch.tensor(0.42), requires_grad=False)
    src.v_scale = torch.nn.Parameter(torch.tensor(0.73), requires_grad=False)
    src._k_scale_float = 0.42
    dst = torch.nn.Module()
    dst.k_scale = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
    dst.v_scale = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
    dst._k_scale_float = 1.0
    _copy_attn_kv_scales(src, dst)
    assert torch.isclose(dst.k_scale, torch.tensor(0.42))
    assert torch.isclose(dst.v_scale, torch.tensor(0.73))
    assert dst._k_scale_float == 0.42

    # Mock `vllm` package hierarchy to verify lazy hook behavior
    registered_models: dict[str, str] = {}
    mock_vllm = types.ModuleType("vllm")

    class _MockRegistry:
        @staticmethod
        def register_model(name: str, target: str) -> None:
            registered_models[name] = target

    mock_vllm.ModelRegistry = _MockRegistry  # type: ignore[attr-defined]
    mock_models_pkg = types.ModuleType("vllm.models")
    mock_ergo_pkg = types.ModuleType("vllm.models.ergo")

    nvidia_imported = {"flag": False}

    def _orig_ergo_getattr(name: str):
        nvidia_imported["flag"] = True
        raise AttributeError(name)

    mock_ergo_pkg.__getattr__ = _orig_ergo_getattr  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", mock_vllm)
    monkeypatch.setitem(sys.modules, "vllm.models", mock_models_pkg)
    monkeypatch.setitem(sys.modules, "vllm.models.ergo", mock_ergo_pkg)
    monkeypatch.setenv("ERGO_LOOP_DIR", "zero")
    monkeypatch.setattr(vllm_ergo_loop, "_REGISTERED", False)

    vllm_ergo_loop.register()
    assert registered_models.get("LoopedErgoForCausalLM") == "vllm_ergo_loop.modeling:LoopedErgoForCausalLM"
    assert nvidia_imported["flag"] is False, "register() must stay lazy in parent API processes"


def test_thinking_mask_noncontiguous_packed_padded_and_fullgraph_compile():
    """Verify Dynamo/CUDA-Graph fullgraph compilation, non-contiguous decode boundaries,
    padded `positions`, and tensor `continuation_thinking`.
    """
    # Seq 1 prefill opens `<think>` (id=10) at pos [0, 1, 2]; Seq 2 is a 1-token decode step at pos [50]
    ids = torch.tensor([2, 10, 42, 99], dtype=torch.long)
    # Padded positions buffer (length 8 > ids length 4, simulating CUDA-graph padded buffer)
    pos_padded = torch.tensor([0, 1, 2, 50, 0, 0, 0, 0], dtype=torch.long)

    m_false = compute_thinking_token_mask(
        ids, 10, 11, positions=pos_padded, continuation_thinking=False
    )
    assert m_false.tolist() == [False, True, True, False]

    m_true = compute_thinking_token_mask(
        ids, 10, 11, positions=pos_padded, continuation_thinking=torch.tensor([1.0])
    )
    assert m_true.tolist() == [False, True, True, True]

    compiled_fn = torch.compile(compute_thinking_token_mask, backend="eager", fullgraph=True)
    m_comp = compiled_fn(
        ids, 10, 11, positions=pos_padded, continuation_thinking=torch.tensor([1.0])
    )
    assert torch.equal(m_comp, m_true)


def test_loop_cd_massive_outlier_preservation_and_non_thinking_coda_bitwise(tmp_path: Path):
    """Verify outlier-channel masking in `loop_cd` and exact `coda_in_curr` preservation
    on non-thinking tokens inside `run_looped_ergo_forward`.
    """
    torch.manual_seed(99)
    final = torch.randn(2, 64, dtype=torch.float32)
    ref = torch.randn(2, 64, dtype=torch.float32)
    # Inject a massive activation outlier in channel 0
    final[0, 0] = 500.0
    ref[0, 0] = 100.0

    out = loop_cd(final, ref, 0.5, rms_match_enabled=True, outlier_rms_thresh=4.0)
    # Outlier channel must be untouched
    assert float(out[0, 0].item()) == 500.0
    # Non-outlier channels must preserve their pre-CD RMS (not shrunk by channel 0)
    rms_before = torch.sqrt(final[0, 1:].square().mean())
    rms_after = torch.sqrt(out[0, 1:].square().mean())
    assert torch.allclose(rms_before, rms_after, rtol=1e-5, atol=1e-5)

    # End-to-end check: non-thinking tokens keep exact fused `coda_in_curr` even if standalone norm differs by 1 ULP
    state = build_tiny_ergo_state(TINY_ERGO_CONFIG, seed=5)
    model = ReferenceErgoModel(TINY_ERGO_CONFIG, state, max_passes=3)
    raw_b = make_synthetic_ergo_bundle(
        hidden_size=TINY_ERGO_CONFIG["hidden_size"],
        num_layers=TINY_ERGO_CONFIG["num_hidden_layers"],
        num_attention_heads=TINY_ERGO_CONFIG["num_attention_heads"],
        num_key_value_heads=TINY_ERGO_CONFIG["num_key_value_heads"],
        head_dim=TINY_ERGO_CONFIG["head_dim"],
        num_experts=TINY_ERGO_CONFIG["num_experts"],
        shared_intermediate_size=TINY_ERGO_CONFIG["shared_intermediate_size"],
        core_start=2,
        core_end=8,  # `ce == n_layers` exercises `coda_first_norm == model.norm` directly!
        passes=2,
        entry_rank=8,
        lora_rank=4,
        zero_gates_and_b=False,
    )
    export_bundle_to_sushi(raw_b, tmp_path / "ce8")
    b_ce8 = load_loop_bundle(tmp_path / "ce8")
    entries, mixers, core_l, coda_l = bind_ref_bundle(model, b_ce8)

    # Perturb standalone `model.norm` return slightly unless called via `pure_torch_residual_norm`
    orig_norm_fwd = model.norm.forward
    model.norm.forward = lambda x: orig_norm_fwd(x) + 0.125  # type: ignore[method-assign]

    # Prompt: [BOS=2, <think>=10, 40, </think>=11, 50] -> tokens 0, 3, 4 are non-thinking!
    ids = torch.tensor([2, 10, 40, 11, 50], dtype=torch.long)
    pos = torch.arange(len(ids), dtype=torch.long)

    model.reset_caches()
    model.set_positions(pos)
    cfg_no_cd = ErgoLoopRuntimeConfig(loop_dir="mem", depth=2, cd_omega=0.0)
    h_no_cd = run_looped_ergo_forward(
        model,
        input_ids=ids,
        positions=pos,
        inputs_embeds=None,
        cfg=cfg_no_cd,
        bundle=b_ce8,
        depth=2,
        device_entries=entries,
        device_mixers=mixers,
        device_core_loras=core_l,
        device_coda_loras=coda_l,
        residual_norm_fn=pure_torch_residual_norm,
        qk_norm_rope_fn=None,
    )

    model.reset_caches()
    model.set_positions(pos)
    cfg_cd = ErgoLoopRuntimeConfig(
        loop_dir="mem",
        depth=2,
        cd_omega=0.3,
        think_start_token_id=10,
        think_end_token_id=11,
    )
    h_cd = run_looped_ergo_forward(
        model,
        input_ids=ids,
        positions=pos,
        inputs_embeds=None,
        cfg=cfg_cd,
        bundle=b_ce8,
        depth=2,
        device_entries=entries,
        device_mixers=mixers,
        device_core_loras=core_l,
        device_coda_loras=coda_l,
        residual_norm_fn=pure_torch_residual_norm,
        qk_norm_rope_fn=None,
    )
    # Non-thinking rows 0, 3, 4 must be bitwise identical to `h_no_cd` (never touched standalone `model.norm`)!
    assert torch.equal(h_cd[0], h_no_cd[0])
    assert torch.equal(h_cd[3], h_no_cd[3])
    assert torch.equal(h_cd[4], h_no_cd[4])
    # Thinking rows 1, 2 were contrast-extrapolated and re-normalized
    assert not torch.equal(h_cd[1], h_no_cd[1])
    assert not torch.equal(h_cd[2], h_no_cd[2])


def test_loopedqwen_pass_rem_deltas_vector_g_base_alpha0_and_square_orientation(tmp_path: Path):
    """Verify `pass_delta` + `rem_delta` (`[n_slots, r]`), vector `g_base` (`[r]`),
    `lora_alpha=0` (unscaled v1 `scale=1.0`), and square `D == r` (`16x16`) orientation!
    """
    st_path = tmp_path / "sq_v2.safetensors"
    js_path = tmp_path / "sq_v2.json"
    d = 16  # Intentionally equal to rank `r = 16` to test square ambiguity!
    r = 16

    # Known non-symmetric matrices so transpose flip would completely change `x @ A @ B`
    lora_a_linear = torch.arange(r * d, dtype=torch.float32).reshape(r, d) * 0.01  # [r, in=d] in torch.Linear
    lora_b_linear = (torch.arange(d * r, dtype=torch.float32).reshape(d, r) + 3.0) * 0.01  # [out=d, r]
    mix_a_linear = (torch.arange(r * d, dtype=torch.float32).reshape(r, d) + 1.0) * 0.01
    mix_b_linear = (torch.arange(d * r, dtype=torch.float32).reshape(d, r) + 5.0) * 0.01

    g_base = torch.linspace(0.5, 1.5, r, dtype=torch.float32)
    pass_delta = torch.tensor(
        [
            [0.0] * r,  # slot 0 (pass 0)
            [0.2] * r,  # slot 1 (pass 1)
            [0.4] * r,  # slot 2 (pass 2)
        ],
        dtype=torch.float32,
    )
    rem_delta = torch.tensor(
        [
            [0.05] * r,  # rem == 0 (final pass)
            [0.10] * r,  # rem == 1
            [0.15] * r,  # rem == 2
        ],
        dtype=torch.float32,
    )

    tensors = {
        "workspace_entry.entry_a": torch.zeros((r, 2 * d), dtype=torch.float32),
        "workspace_entry.entry_b": torch.zeros((d, r), dtype=torch.float32),
        "workspace_entry.g_state_base": torch.zeros((d,), dtype=torch.float32),
        "workspace_entry.g_mix_base": torch.zeros((d,), dtype=torch.float32),
        "core_steps.0.mixer.norm.weight": torch.ones((d,), dtype=torch.float32),
        "core_steps.0.mixer.mix_a": mix_a_linear,
        "core_steps.0.mixer.mix_b": mix_b_linear,
        "core_steps.0.mixer.gamma": torch.ones((d,), dtype=torch.float32) * 0.1,
        "core_steps.0.mixer.delta_kappa": torch.zeros((d,), dtype=torch.float32),
        "core_steps.0.layer.attention.wo.lora_a": lora_a_linear,
        "core_steps.0.layer.attention.wo.lora_b": lora_b_linear,
        "core_steps.0.layer.attention.wo.g_base": g_base,
        "core_steps.0.layer.attention.wo.pass_delta": pass_delta,
        "core_steps.0.layer.attention.wo.rem_delta": rem_delta,
    }
    save_safetensors(tensors, str(st_path))
    js_path.write_text(
        json.dumps({
            "T_max": 3,
            "loop_config": {
                "core_start": 1,
                "core_end": 2,
                "num_passes": 3,
                "lora_rank": r,
                "lora_alpha": 0.0,  # v1 unscaled -> alpha_over_r must be 1.0, NOT 0.0!
            },
        })
    )

    bundle = load_loop_bundle(st_path, target_depth=3)
    # Check square CrossPassMixer orientation: mix_a_linear.T == mix_a
    mx = bundle.mixers_for_pass(1)[1]
    assert torch.allclose(mx.mix_a, mix_a_linear.t())
    assert torch.allclose(mx.mix_b, mix_b_linear.t())

    # On target_depth=3:
    #   pass 1 -> p_idx=0, rem_idx=1 -> rank_gate = (1.0 + pass_delta[0] + rem_delta[1]) * g_base
    #   pass 2 -> p_idx=1, rem_idx=0 -> rank_gate = (1.0 + pass_delta[1] + rem_delta[0]) * g_base
    wo_p1 = bundle.core_lora_for_pass(1)[1].wo
    assert wo_p1 is not None
    x_test = torch.randn(4, d, dtype=torch.float32)
    gate_p1 = (1.0 + pass_delta[0] + rem_delta[1]) * g_base
    expected_p1 = ((x_test @ lora_a_linear.t()) * gate_p1) @ lora_b_linear.t()
    got_p1 = lora_delta(x_test, wo_p1[0], wo_p1[1], wo_p1[2], torch.float32)
    assert torch.allclose(got_p1, expected_p1, atol=1e-6)

    wo_p2 = bundle.core_lora_for_pass(2)[1].wo
    assert wo_p2 is not None
    gate_p2 = (1.0 + pass_delta[1] + rem_delta[0]) * g_base
    expected_p2 = ((x_test @ lora_a_linear.t()) * gate_p2) @ lora_b_linear.t()
    got_p2 = lora_delta(x_test, wo_p2[0], wo_p2[1], wo_p2[2], torch.float32)
    assert torch.allclose(got_p2, expected_p2, atol=1e-6)


def test_security_path_validation_and_unsupported_adapter_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from vllm_ergo_loop.config import resolve_checkpoint_path

    # Nonexistent local path containing `:` must NOT trigger HF Hub download, and must raise FileNotFoundError on load
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected HF Hub call"))  # type: ignore[attr-defined]
    fake_hf.snapshot_download = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected HF Hub call"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    resolved_local = resolve_checkpoint_path("/mnt/nonexistent_ergo_mount:exp1")
    assert resolved_local == "/mnt/nonexistent_ergo_mount:exp1"
    with pytest.raises(FileNotFoundError):
        load_loop_bundle(resolved_local)

    # Subpath traversal in `org/repo:subpath` must raise ValueError immediately
    with pytest.raises(ValueError, match="Unsafe subpath"):
        resolve_checkpoint_path("Amazon-FMR/Ergo-loop:../../etc/passwd")

    # `control=True` with `depth > 1` must raise ValueError
    state = build_tiny_ergo_state(TINY_ERGO_CONFIG, seed=3)
    model = ReferenceErgoModel(TINY_ERGO_CONFIG, state, max_passes=3)
    bz = load_loop_bundle("zero", hidden_size=128, num_layers=8, num_dense_blocks=1, target_depth=2)
    bz.control = True
    entries, mixers, core_l, coda_l = bind_ref_bundle(model, bz)
    with pytest.raises(ValueError, match="control=True"):
        run_looped_ergo_forward(
            model,
            input_ids=torch.tensor([2, 3], dtype=torch.long),
            positions=torch.tensor([0, 1], dtype=torch.long),
            inputs_embeds=None,
            cfg=ErgoLoopRuntimeConfig(loop_dir="zero", depth=2),
            bundle=bz,
            depth=2,
            device_entries=entries,
            device_mixers=mixers,
            device_core_loras=core_l,
            device_coda_loras=coda_l,
            residual_norm_fn=pure_torch_residual_norm,
            qk_norm_rope_fn=None,
        )

    # Unconsumed / routed-expert LoRA keys in trainer checkpoint must raise ValueError
    bad_tr = tmp_path / "bad_routed_lora"
    bad_tr.mkdir()
    st_file = bad_tr / "loop.safetensors"
    save_safetensors(
        {
            "loop.entry.p1.gs": torch.zeros((1, 64), dtype=torch.float32),
            "loop.entry.p1.gm": torch.zeros((1, 64), dtype=torch.float32),
            "loop.entry.p1.a": torch.zeros((128, 8), dtype=torch.float32),
            "loop.entry.p1.b": torch.zeros((8, 64), dtype=torch.float32),
            "loop.p1.blocks.2.feed_forward.rexp_up.lora_a": torch.randn((4, 64, 4), dtype=torch.float32),
            "loop.p1.blocks.2.feed_forward.rexp_up.lora_b": torch.randn((4, 4, 32), dtype=torch.float32),
        },
        str(st_file),
    )
    (bad_tr / "loop_config.json").write_text(
        json.dumps({
            "format": "exl3-mlx-ergo-loop-v1",
            "loop_sha256": hashlib.sha256(st_file.read_bytes()).hexdigest(),
            "spec": {"core_start": 2, "core_end": 4, "passes": 2, "entry_rank": 8, "lora_rank": 4},
        })
    )
    with pytest.raises(ValueError, match="Unsupported|routed"):
        load_loop_bundle(bad_tr)

    # `export_sushi_ergo` must refuse distinct per-pass core LoRA (`p1 != p2`)
    b1 = make_synthetic_ergo_bundle(
        hidden_size=64,
        num_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        shared_intermediate_size=32,
        core_start=2,
        core_end=4,
        passes=3,
        seed=1,
    )
    b2 = make_synthetic_ergo_bundle(
        hidden_size=64,
        num_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        shared_intermediate_size=32,
        core_start=2,
        core_end=4,
        passes=3,
        seed=2,
    )
    b1.core_lora_by_pass[2] = b2.core_lora_by_pass[1]
    with pytest.raises(ValueError, match="separate/per-pass|differ"):
        export_bundle_to_sushi(b1, tmp_path / "bad_sep_export")


def test_inplace_hot_reload_preserves_data_ptrs_and_typing_hints():
    """Verify CUDA-graph-safe `copy_from_()` keeps every tensor `data_ptr()` intact
    and `typing.get_type_hints()` succeeds across package functions.
    """
    import typing
    import vllm_ergo_loop.config as cfg_mod
    import vllm_ergo_loop.math_ops as math_mod
    import vllm_ergo_loop.modeling as mod_mod
    import vllm_ergo_loop.worker_ext as ext_mod

    for fn in (
        cfg_mod.resolve_checkpoint_path,
        math_mod.entry_apply,
        math_mod.loop_cd,
        math_mod.compute_thinking_token_mask,
        mod_mod.call_ergo_layer,
        mod_mod.run_looped_ergo_forward,
        ext_mod.LoopedErgoWorkerExtension.get_loop_status,
    ):
        hints = typing.get_type_hints(fn)
        assert isinstance(hints, dict)

    b_a = make_synthetic_ergo_bundle(
        hidden_size=64,
        num_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        shared_intermediate_size=32,
        core_start=2,
        core_end=4,
        passes=2,
        lora_scale=1.5,
        zero_gates_and_b=False,
        seed=10,
    )
    b_b = make_synthetic_ergo_bundle(
        hidden_size=64,
        num_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        shared_intermediate_size=32,
        core_start=2,
        core_end=4,
        passes=2,
        lora_scale=3.0,  # Different LoRA scale must fold into `B` in-place!
        zero_gates_and_b=False,
        seed=20,
    )
    dev = torch.device("cpu")
    ew_dst = b_a.entries[1].to(dev)
    ew_src = b_b.entries[1].to(dev)
    ew_ptrs = (ew_dst.gs.data_ptr(), ew_dst.gm.data_ptr(), ew_dst.a.data_ptr(), ew_dst.b.data_ptr())
    ew_dst.copy_from_(ew_src)
    assert (ew_dst.gs.data_ptr(), ew_dst.gm.data_ptr(), ew_dst.a.data_ptr(), ew_dst.b.data_ptr()) == ew_ptrs
    assert torch.equal(ew_dst.gs, ew_src.gs)

    sh_dst = math_mod.ShardedErgoLayerLoRA(
        b_a.core_lora_by_pass[1][2],
        tp_rank=0,
        tp_size=1,
        total_q_heads=4,
        total_kv_heads=2,
        head_dim=16,
        local_q_size=64,
        local_kv_size=32,
        wo_local_in=64,
        shexp_local_inter=32,
        mlp_local_inter=None,
        device=dev,
    )
    sh_src = math_mod.ShardedErgoLayerLoRA(
        b_b.core_lora_by_pass[1][2],
        tp_rank=0,
        tp_size=1,
        total_q_heads=4,
        total_kv_heads=2,
        head_dim=16,
        local_q_size=64,
        local_kv_size=32,
        wo_local_in=64,
        shexp_local_inter=32,
        mlp_local_inter=None,
        device=dev,
    )
    wo_ptrs = (sh_dst.wo[0].data_ptr(), sh_dst.wo[1].data_ptr())  # type: ignore[index]
    sh_dst.copy_from_(sh_src)
    assert (sh_dst.wo[0].data_ptr(), sh_dst.wo[1].data_ptr()) == wo_ptrs  # type: ignore[index]
    assert torch.equal(sh_dst.wo[1], sh_src.wo[1])  # type: ignore[index]

