#!/usr/bin/env python3
"""Export or synthesize a Looped Ergo stem checkpoint in `sushi-ergo-loop-v1` format.

Usage:
  # 1. Export a trained kforge / stem loop checkpoint for `sushi --loop` & `vllm_ergo_loop`:
  python3 tools/export_sushi_ergo.py <ckpt/step-N | ckpt/step-N/loop | ckpt.safetensors> --out <dir> [--zero]

  # 2. Generate a standalone zero-gate / zero-LoRA identity bundle for day-0 Gate 0 / Gate V1 testing:
  python3 tools/export_sushi_ergo.py --init-zero --out <dir> [--hidden 8192] [--layers 64] [--core 32 48]

  # 3. Validate an existing `sushi-ergo-loop-v1` export directory:
  python3 tools/export_sushi_ergo.py --check <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "vllm_ergo_loop"))

from vllm_ergo_loop.math_ops import (  # noqa: E402
    SUSHI_ERGO_LOOP_FORMAT,
    ErgoLayerLoRA,
    LoopAdapterBundle,
    WorkspaceEntryWeights,
    load_loop_bundle,
)

ADAPTER_FORMAT = "exl3-mlx-ergo-short-text-v1"
ADAPTER_FORMAT_WIDE = ADAPTER_FORMAT + "-wide1"
ENGINE_SEMANTICS = "ergo-fp32-gated-residual-hybrid-swa-nope-v1"

_FIELD_TO_SUSHI_SPEC: tuple[tuple[str, str, str], ...] = (
    ("wqkv", "wqkv", "attention.wqkv"),
    ("wq", "wq", "attention.wq"),
    ("wk", "wk", "attention.wk"),
    ("wv", "wv", "attention.wv"),
    ("wkv", "wkv", "attention.wkv"),
    ("wo", "wo", "attention.wo"),
    ("router", "router", "feed_forward.gate_kernel"),
    ("shexp_up", "shexp_up", "feed_forward.shared_up_proj"),
    ("shexp_down", "shexp_down", "feed_forward.shared_down_proj"),
)


def _save_f32_safetensors_with_sha(tensors: dict[str, torch.Tensor], path: Path) -> str:
    clean = {
        k: tensors[k].detach().to(device="cpu", dtype=torch.float32).contiguous()
        for k in sorted(tensors.keys())
    }
    for k, v in clean.items():
        if not torch.isfinite(v).all():
            raise ValueError(f"Refusing to write non-finite tensor {k!r} to {path}")
    save_safetensors(clean, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_pass_shared_core_lora(core_by_pass: dict[int, dict[int, ErgoLayerLoRA]]) -> None:
    """Verify every pass `q >= 2` carries identical `(A, B, scale)` tensors to pass `1`."""
    if len(core_by_pass) <= 1:
        return
    base = core_by_pass[min(core_by_pass.keys())]
    for q, qmap in sorted(core_by_pass.items()):
        if set(qmap.keys()) != set(base.keys()):
            raise ValueError(
                f"sushi-ergo-loop-v1 stem format requires pass-shared core LoRA layers; "
                f"pass {q} layers {sorted(qmap)} != {sorted(base)}"
            )
        for lid in base:
            l1, lq = base[lid], qmap[lid]
            if l1 is lq:
                continue
            for field_name, _, _ in _FIELD_TO_SUSHI_SPEC + (
                ("mlp_up", "mlp_up", ""),
                ("mlp_down", "mlp_down", ""),
            ):
                p1 = getattr(l1, field_name)
                pq = getattr(lq, field_name)
                if (p1 is None) != (pq is None):
                    raise ValueError(
                        f"sushi-ergo-loop-v1 stem format cannot export per-pass distinct LoRA "
                        f"(layer {lid}.{field_name} differs on pass {q})"
                    )
                if p1 is not None and pq is not None:
                    if (
                        abs(float(p1[2]) - float(pq[2])) > 1e-7
                        or p1[0].shape != pq[0].shape
                        or p1[1].shape != pq[1].shape
                        or not torch.allclose(p1[0], pq[0], atol=1e-7)
                        or not torch.allclose(p1[1], pq[1], atol=1e-7)
                    ):
                        raise ValueError(
                            f"sushi-ergo-loop-v1 stem format cannot export separate/per-pass LoRA "
                            f"(layer {lid}.{field_name} weights differ on pass {q})"
                        )


def _export_lora_part(
    layer_map: dict[int, ErgoLayerLoRA],
    out_dir: Path,
    *,
    rank: int,
    alpha: float,
    base_identity: dict[str, Any],
    source_meta: dict[str, Any],
) -> Optional[dict[str, Any]]:
    non_empty = {int(lid): ll for lid, ll in sorted(layer_map.items()) if not ll.is_empty()}
    if not non_empty:
        return None

    flat: dict[str, torch.Tensor] = {}
    per_layer_targets: dict[int, list[str]] = {}
    want_scale = float(alpha) / float(rank)

    for lid, ll in non_empty.items():
        if ll.mlp_up is not None or ll.mlp_down is not None:
            raise ValueError(
                f"Layer {lid} carries dense MLP LoRA (mlp_up/mlp_down), which sushi-ergo-loop-v1 does not serve"
            )
        layer_tgts: list[str] = []
        for field_name, tgt_name, subpath in _FIELD_TO_SUSHI_SPEC:
            pair = getattr(ll, field_name)
            if pair is None:
                continue
            a, b, sc = pair
            if a.shape[1] != rank or b.shape[0] != rank:
                raise ValueError(
                    f"Layer {lid}.{tgt_name} rank ({a.shape[1]}, {b.shape[0]}) != adapter rank {rank}"
                )
            ratio = float(sc) / want_scale if want_scale != 0.0 else 0.0
            b_adj = b * ratio if abs(ratio - 1.0) > 1e-7 else b
            flat[f"blocks.{lid}.{subpath}.lora_a"] = a
            flat[f"blocks.{lid}.{subpath}.lora_b"] = b_adj
            layer_tgts.append(tgt_name)
        layer_tgts.sort()
        if not layer_tgts:
            raise ValueError(f"Layer {lid} has no exportable Ergo LoRA targets")
        per_layer_targets[lid] = layer_tgts

    first_lid = next(iter(per_layer_targets))
    sorted_targets = per_layer_targets[first_lid]
    for lid, tgts in per_layer_targets.items():
        if tgts != sorted_targets:
            raise ValueError(
                f"All adapted layers in a sushi adapter must share identical targets; "
                f"layer {lid} has {tgts} != layer {first_lid} {sorted_targets}"
            )

    out_dir.mkdir(parents=True, exist_ok=False)
    sha = _save_f32_safetensors_with_sha(flat, out_dir / "adapter.safetensors")
    is_basic = sorted_targets == ["wo", "wqkv"]
    cfg: dict[str, Any] = {
        "format": ADAPTER_FORMAT if is_basic else ADAPTER_FORMAT_WIDE,
        "engine_semantics": ENGINE_SEMANTICS,
        "activation_mode": "checkpoint",
        "rank": int(rank),
        "alpha": float(alpha),
        "adapter_layers": sorted(non_empty.keys()),
        "expert_adapter_layers": [],
        "adapter_sha256": sha,
        "base_identity": base_identity,
        "training": source_meta,
    }
    if not is_basic:
        cfg["targets"] = sorted_targets
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return {
        "layers": cfg["adapter_layers"],
        "adapter_sha256": sha,
        "targets": sorted_targets,
    }


def make_synthetic_ergo_bundle(
    *,
    hidden_size: int = 8192,
    num_layers: int = 64,
    num_dense_blocks: int = 1,
    num_attention_heads: int = 64,
    num_key_value_heads: int = 8,
    head_dim: int = 128,
    num_experts: int = 256,
    shared_intermediate_size: int = 8192,
    core_start: int = 32,
    core_end: int = 48,
    passes: int = 2,
    entry_rank: int = 64,
    lora_rank: int = 16,
    lora_scale: float = 2.0,
    zero_gates_and_b: bool = True,
    seed: int = 4242,
) -> LoopAdapterBundle:
    """Build a complete stem `LoopAdapterBundle` covering Ergo's 5 standard MoE-layer LoRA sites."""
    if core_start < num_dense_blocks:
        raise ValueError(
            f"core_start={core_start} must be >= num_dense_blocks={num_dense_blocks} on Ergo"
        )
    rng = np.random.default_rng(int(seed))
    qkv_out = (num_attention_heads + 2 * num_key_value_heads) * head_dim
    wo_in = num_attention_heads * head_dim

    entries: dict[int, WorkspaceEntryWeights] = {}
    for q in range(1, passes):
        a = (rng.standard_normal((2 * hidden_size, entry_rank)) / math.sqrt(2 * hidden_size)).astype(np.float32)
        b = (rng.standard_normal((entry_rank, hidden_size)) * 1e-3).astype(np.float32)
        if zero_gates_and_b:
            gs = np.zeros((1, hidden_size), dtype=np.float32)
            gm = np.zeros((1, hidden_size), dtype=np.float32)
        else:
            gs = (rng.standard_normal((1, hidden_size)) * 0.05).astype(np.float32)
            gm = (rng.standard_normal((1, hidden_size)) * 0.05).astype(np.float32)
        entries[q] = WorkspaceEntryWeights(
            gs=torch.from_numpy(gs),
            gm=torch.from_numpy(gm),
            a=torch.from_numpy(a),
            b=torch.from_numpy(b),
            is_zero=bool(zero_gates_and_b),
        )

    def _draw_pair(din: int, dout: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        a_arr = (rng.uniform(-1.0, 1.0, (din, lora_rank)) / math.sqrt(din)).astype(np.float32)
        if zero_gates_and_b:
            b_arr = np.zeros((lora_rank, dout), dtype=np.float32)
        else:
            b_arr = (rng.standard_normal((lora_rank, dout)) * 0.01).astype(np.float32)
        return (torch.from_numpy(a_arr), torch.from_numpy(b_arr), float(lora_scale))

    def _draw_layer(lid: int) -> ErgoLayerLoRA:
        is_moe = lid >= num_dense_blocks
        return ErgoLayerLoRA(
            wqkv=_draw_pair(hidden_size, qkv_out),
            wo=_draw_pair(wo_in, hidden_size),
            router=_draw_pair(hidden_size, num_experts) if is_moe else None,
            shexp_up=_draw_pair(hidden_size, shared_intermediate_size) if is_moe else None,
            shexp_down=_draw_pair(shared_intermediate_size, hidden_size) if is_moe else None,
        )

    shared_core = {lid: _draw_layer(lid) for lid in range(core_start, core_end)}
    coda_lora = {lid: _draw_layer(lid) for lid in range(core_end, num_layers)}
    return LoopAdapterBundle(
        format_name=SUSHI_ERGO_LOOP_FORMAT,
        core_start=core_start,
        core_end=core_end,
        passes=passes,
        hidden_size=hidden_size,
        hc_mult=1,
        entry_rank=entry_rank,
        lora_rank=lora_rank,
        lora_scale=lora_scale,
        control=False,
        entries=entries,
        core_lora_by_pass={q: shared_core for q in range(1, passes)},
        coda_lora=coda_lora,
    )


def export_bundle_to_sushi(
    bundle: LoopAdapterBundle,
    out_dir: Union[str, Path],
    *,
    zero: bool = False,
    lora_round: Optional[str] = None,
    base_identity: Optional[dict[str, Any]] = None,
    source_note: str = "export_sushi_ergo.py",
) -> dict[str, Any]:
    if zero:
        bundle = bundle.zeroed()
    if bundle.hc_mult != 1:
        raise ValueError(f"Ergo requires hc_mult=1, got {bundle.hc_mult}")
    if bundle.mixers_by_pass:
        for mmap in bundle.mixers_by_pass.values():
            if any(not m.is_zero for m in mmap.values()):
                raise ValueError(
                    "Non-zero CrossPassMixer cannot be exported to stem sushi-ergo-loop-v1 format"
                )
    _verify_pass_shared_core_lora(bundle.core_lora_by_pass)

    eff_round = str(lora_round if lora_round is not None else bundle.lora_round)
    if eff_round not in ("trainer", "sushi"):
        raise ValueError(f"Invalid lora_round={eff_round!r}; expected 'trainer' or 'sushi'")

    rank = int(bundle.lora_rank)
    scale = float(np.float32(bundle.lora_scale))
    alpha = float(scale) * rank
    if np.float32(alpha / rank) != np.float32(scale):
        raise ValueError(f"lora_scale={scale} does not round-trip through float32(alpha / rank) at rank={rank}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)

    entry_tensors: dict[str, torch.Tensor] = {}
    for q in range(1, bundle.passes):
        ew = bundle.entry_for_pass(q)
        if ew.norm_s_weight is not None and not torch.allclose(ew.norm_s_weight, torch.ones_like(ew.norm_s_weight)):
            raise ValueError(
                "sushi-ergo-loop-v1 WorkspaceEntry uses unit RMSNorm; learned norm_s.weight != 1 cannot be exported losslessly"
            )
        if ew.norm_a_weight is not None and not torch.allclose(ew.norm_a_weight, torch.ones_like(ew.norm_a_weight)):
            raise ValueError(
                "sushi-ergo-loop-v1 WorkspaceEntry uses unit RMSNorm; learned norm_a.weight != 1 cannot be exported losslessly"
            )
        gs = ew.gs.reshape(1, bundle.hidden_size)
        gm = ew.gm.reshape(1, bundle.hidden_size)
        entry_tensors[f"entry.p{q}.gs"] = gs
        entry_tensors[f"entry.p{q}.gm"] = gm
        entry_tensors[f"entry.p{q}.a"] = ew.a
        entry_tensors[f"entry.p{q}.b"] = ew.b

    entry_sha = _save_f32_safetensors_with_sha(entry_tensors, out / "entry.safetensors")
    ident = base_identity or {"model_type": "ergo", "architectures": ["ErgoForCausalLM"]}
    src_info = {"source": source_note, "zeroed": bool(zero)}

    adapters_meta: dict[str, Any] = {}
    core_map = bundle.core_lora_for_pass(1)
    core_info = _export_lora_part(
        core_map,
        out / "core",
        rank=rank,
        alpha=alpha,
        base_identity=ident,
        source_meta=src_info,
    )
    if core_info is not None:
        adapters_meta["core"] = core_info

    coda_info = _export_lora_part(
        bundle.coda_lora,
        out / "coda",
        rank=rank,
        alpha=alpha,
        base_identity=ident,
        source_meta=src_info,
    )
    if coda_info is not None:
        adapters_meta["coda"] = coda_info

    meta = {
        "format": SUSHI_ERGO_LOOP_FORMAT,
        "core": [int(bundle.core_start), int(bundle.core_end)],
        "coda": sorted(int(lid) for lid in bundle.coda_lora.keys() if not bundle.coda_lora[lid].is_empty()),
        "passes": int(bundle.passes),
        "entry_rank": int(bundle.entry_rank),
        "hidden": int(bundle.hidden_size),
        "hc_mult": 1,
        "lora_rank": rank,
        "lora_scale": scale,
        "lora_round": eff_round,
        "control": bool(bundle.control),
        "zero_gates": {
            f"p{q}": bool(bundle.entry_for_pass(q).is_zero)
            for q in range(1, bundle.passes)
        },
        "entry_sha256": entry_sha,
        "adapters": adapters_meta,
        "source": src_info,
    }
    (out / "loop.json").write_text(json.dumps(meta, indent=2) + "\n")
    check_sushi_ergo_export(out)
    return meta


def check_sushi_ergo_export(out_dir: Union[str, Path]) -> dict[str, Any]:
    """Verify `loop.json`, `entry.safetensors`, `core/`, and `coda/` against `ergo_loop.zig` rules."""
    out = Path(out_dir)
    meta = json.loads((out / "loop.json").read_text())
    if meta.get("format") != SUSHI_ERGO_LOOP_FORMAT:
        raise ValueError(f"{out}: format {meta.get('format')!r} != {SUSHI_ERGO_LOOP_FORMAT!r}")
    cs, ce = int(meta["core"][0]), int(meta["core"][1])
    if cs < 0 or cs >= ce:
        raise ValueError(f"{out}: invalid core [{cs}, {ce})")
    passes = int(meta["passes"])
    if not (2 <= passes <= 8):
        raise ValueError(f"{out}: passes={passes} outside 2..8")
    if int(meta["hc_mult"]) != 1:
        raise ValueError(f"{out}: Ergo requires hc_mult=1, got {meta['hc_mult']}")
    if meta.get("lora_round") not in ("trainer", "sushi"):
        raise ValueError(f"{out}: invalid lora_round={meta.get('lora_round')!r}")

    lora_scale = float(meta["lora_scale"])
    if not math.isfinite(lora_scale) or lora_scale <= 0.0:
        raise ValueError(f"{out}: lora_scale must be finite and > 0, got {lora_scale}")

    entry_path = out / "entry.safetensors"
    if hashlib.sha256(entry_path.read_bytes()).hexdigest() != meta["entry_sha256"]:
        raise ValueError(f"{entry_path}: sha256 mismatch")

    et = load_safetensors(str(entry_path))
    d = int(meta["hidden"])
    r = int(meta["entry_rank"])
    if d < 1 or r < 1:
        raise ValueError(f"{out}: hidden={d} and entry_rank={r} must be >= 1")
    want_shapes: dict[str, tuple[int, int]] = {}
    for q in range(1, passes):
        want_shapes[f"entry.p{q}.gs"] = (1, d)
        want_shapes[f"entry.p{q}.gm"] = (1, d)
        want_shapes[f"entry.p{q}.a"] = (2 * d, r)
        want_shapes[f"entry.p{q}.b"] = (r, d)
    if set(et.keys()) != set(want_shapes.keys()):
        raise ValueError(f"{entry_path}: key set {sorted(et.keys())} != {sorted(want_shapes.keys())}")
    for k, sh in want_shapes.items():
        t = et[k]
        if t.dtype != torch.float32 or tuple(t.shape) != sh:
            raise ValueError(f"{k}: got dtype={t.dtype} shape={tuple(t.shape)}, expected float32 {sh}")
        if not torch.isfinite(t).all():
            raise ValueError(f"{k}: contains non-finite values")

    tgt_to_subpath = {tgt: sub for _, tgt, sub in _FIELD_TO_SUSHI_SPEC}

    for part, info in (meta.get("adapters") or {}).items():
        adir = out / part
        acfg = json.loads((adir / "adapter_config.json").read_text())
        ast_path = adir / "adapter.safetensors"
        ast_bytes = ast_path.read_bytes()
        if hashlib.sha256(ast_bytes).hexdigest() != acfg["adapter_sha256"]:
            raise ValueError(f"{adir}: adapter.safetensors sha256 mismatch")
        if acfg["adapter_sha256"] != info["adapter_sha256"]:
            raise ValueError(f"{adir}: adapter_sha256 disagrees with loop.json")

        arank = int(acfg["rank"])
        aalpha = float(acfg["alpha"])
        if not (1 <= arank <= 128) or not math.isfinite(aalpha) or aalpha <= 0.0:
            raise ValueError(f"{adir}: invalid rank={arank} or alpha={aalpha}")
        # Exact float32 equality, matching `ergo_loop.zig:checkAdapters` (`a.scale != mt.lora_scale`)
        if np.float32(aalpha / float(arank)) != np.float32(lora_scale):
            raise ValueError(
                f"{adir}: float32(alpha/rank)={np.float32(aalpha / float(arank))} "
                f"!= float32(lora_scale)={np.float32(lora_scale)}"
            )

        tgts = list(acfg.get("targets", ["wo", "wqkv"]))
        if tgts != sorted(set(tgts)) or not tgts:
            raise ValueError(f"{adir}: targets {tgts} must be non-empty and strictly sorted")
        layer_ids = [int(lid) for lid in acfg["adapter_layers"]]
        if len(layer_ids) != len(set(layer_ids)) or not layer_ids:
            raise ValueError(f"{adir}: adapter_layers must be non-empty and distinct")
        for lid in layer_ids:
            if part == "core" and not (cs <= lid < ce):
                raise ValueError(f"{adir}: core layer {lid} outside [{cs}, {ce})")
            if part == "coda" and lid < ce:
                raise ValueError(f"{adir}: coda layer {lid} < core_end={ce}")

        atensors = load_safetensors(str(ast_path))
        want_keys: set[str] = set()
        for lid in layer_ids:
            for tgt in tgts:
                if tgt not in tgt_to_subpath:
                    raise ValueError(f"{adir}: unknown target {tgt!r}")
                sub = tgt_to_subpath[tgt]
                ka = f"blocks.{lid}.{sub}.lora_a"
                kb = f"blocks.{lid}.{sub}.lora_b"
                want_keys.add(ka)
                want_keys.add(kb)
                if ka not in atensors or kb not in atensors:
                    raise ValueError(f"{adir}: missing {ka} / {kb} in adapter.safetensors")
                ta, tb = atensors[ka], atensors[kb]
                if ta.dtype != torch.float32 or tb.dtype != torch.float32:
                    raise ValueError(f"{adir}: {ka}/{kb} must be F32")
                if ta.ndim != 2 or tb.ndim != 2 or ta.shape[1] != arank or tb.shape[0] != arank:
                    raise ValueError(
                        f"{adir}: {ka}={tuple(ta.shape)} / {kb}={tuple(tb.shape)} do not match rank={arank}"
                    )
                if not (torch.isfinite(ta).all() and torch.isfinite(tb).all()):
                    raise ValueError(f"{adir}: non-finite values in {ka}/{kb}")
        if set(atensors.keys()) != want_keys:
            raise ValueError(f"{adir}: unexpected extra keys in adapter.safetensors")

    return meta


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", nargs="?", help="Source loop checkpoint dir or .safetensors file")
    ap.add_argument("--out", help="Destination sushi-ergo-loop-v1 directory")
    ap.add_argument("--check", metavar="DIR", help="Validate an existing sushi-ergo-loop-v1 export directory")
    ap.add_argument("--init-zero", action="store_true", help="Synthesize a zero-gate/zero-B identity export")
    ap.add_argument("--init-random", action="store_true", help="Synthesize a non-zero random export (for tests)")
    ap.add_argument("--zero", action="store_true", help="Zero all entry gates and LoRA-B weights on export")
    ap.add_argument("--lora-round", choices=("trainer", "sushi"), default=None)
    ap.add_argument("--hidden", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--shared-inter", type=int, default=8192)
    ap.add_argument("--core", nargs=2, type=int, metavar=("START", "END"), default=[32, 48])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--entry-rank", type=int, default=64)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-scale", type=float, default=2.0)
    args = ap.parse_args(argv)

    if args.check:
        meta = check_sushi_ergo_export(args.check)
        print(json.dumps({"status": "ok", "format": meta["format"], "core": meta["core"], "passes": meta["passes"]}))
        return

    if not args.out:
        ap.error("--out <dir> is required unless --check is used")

    if args.init_zero or args.init_random:
        bundle = make_synthetic_ergo_bundle(
            hidden_size=args.hidden,
            num_layers=args.layers,
            num_attention_heads=args.heads,
            num_key_value_heads=args.kv_heads,
            head_dim=args.head_dim,
            num_experts=args.experts,
            shared_intermediate_size=args.shared_inter,
            core_start=args.core[0],
            core_end=args.core[1],
            passes=args.passes,
            entry_rank=args.entry_rank,
            lora_rank=args.lora_rank,
            lora_scale=args.lora_scale,
            zero_gates_and_b=bool(args.init_zero or args.zero),
        )
        meta = export_bundle_to_sushi(
            bundle,
            args.out,
            zero=args.zero,
            lora_round=args.lora_round,
            source_note="synthetic-init-zero" if args.init_zero else "synthetic-init-random",
        )
    else:
        if not args.src:
            ap.error("Provide <src> checkpoint path or --init-zero")
        bundle = load_loop_bundle(args.src, zero=args.zero)
        meta = export_bundle_to_sushi(
            bundle,
            args.out,
            zero=args.zero,
            lora_round=args.lora_round,
            source_note=str(args.src),
        )

    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("format", "core", "coda", "passes", "lora_scale", "lora_round", "control", "zero_gates")
            }
        )
    )


if __name__ == "__main__":
    main()
