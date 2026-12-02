"""Runtime configuration resolution for Looped Amazon Ergo (`vllm_ergo_loop`).

Supports configuration via `ERGO_LOOP_*` environment variables (matching `dsv41_loop`),
`VLLM_LOOPED_ERGO_*` / `VLLM_LOOPED_*` aliases (matching `vllm_looped_qwen38`), or
`"looped_ergo"` inside `config.json` / `--hf-overrides`.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

DEFAULT_ERGO_HIDDEN_SIZE = 8192
DEFAULT_ERGO_NUM_LAYERS = 64
DEFAULT_ERGO_CORE_START = 32
DEFAULT_ERGO_CORE_END = 48

_ZERO_SPECS = frozenset({"zero", "none", "identity"})
_DISABLED_SPECS = frozenset({"", "0", "false", "off", "disable", "disabled"})
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _first_env(*names: str) -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    return ""


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if not s:
        return default
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Expected boolean flag value, got {val!r}")


def _parse_optional_int(raw: str, fallback: Optional[int] = None) -> Optional[int]:
    s = raw.strip()
    if not s:
        return fallback
    return int(s)


def default_core_span_for_layers(num_layers: int, num_dense_blocks: int = 1) -> tuple[int, int]:
    """Select an aligned middle-upper 1/4 core span (`[32, 48)` on 64-layer Ergo)."""
    if num_layers == DEFAULT_ERGO_NUM_LAYERS:
        cs, ce = DEFAULT_ERGO_CORE_START, DEFAULT_ERGO_CORE_END
    else:
        cs = max(int(num_dense_blocks), num_layers // 2)
        ce = max(cs + 1, (3 * num_layers) // 4)
    if cs < int(num_dense_blocks):
        cs = int(num_dense_blocks)
    if ce <= cs or ce > num_layers:
        raise ValueError(
            f"Cannot form valid loop core span for num_layers={num_layers}, "
            f"num_dense_blocks={num_dense_blocks} (got [{cs}, {ce}))"
        )
    return cs, ce


def _looks_like_hf_repo_id(raw: str) -> bool:
    if raw.startswith((".", "/", "~")) or "\\" in raw or ".." in raw.split("/"):
        return False
    return _HF_REPO_RE.fullmatch(raw) is not None


def _validate_safe_subpath(subpath: str) -> str:
    clean = subpath.strip("/")
    if not clean:
        return ""
    parts = Path(clean).parts
    if Path(clean).is_absolute() or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe subpath {subpath!r} in Hugging Face checkpoint spec")
    return "/".join(parts)


def resolve_checkpoint_path(spec: str) -> str:
    """Resolve local directory/file, `'zero'` identity spec, or `'org/repo[:subpath]'` HF Hub spec."""
    raw = spec.strip()
    if not raw or raw.lower() in _DISABLED_SPECS:
        return ""
    if raw.lower() in _ZERO_SPECS:
        return "zero"

    cand = Path(raw).expanduser()
    if cand.exists():
        return str(cand.resolve())

    # Support `org/repo:path/to/ckpt.safetensors`, `org/repo:subdir`, or bare `org/repo`
    # strictly when `repo_id` is a valid two-segment HF repo ID (never a local `/mnt/a:b` path).
    if ":" in raw and not raw.startswith(("/", ".", "~")):
        repo_id, raw_subpath = raw.split(":", 1)
        if _looks_like_hf_repo_id(repo_id):
            subpath = _validate_safe_subpath(raw_subpath)
            from huggingface_hub import hf_hub_download, snapshot_download

            if subpath.endswith(".safetensors"):
                local_ckpt = Path(hf_hub_download(repo_id=repo_id, filename=subpath)).resolve()
                meta_rel = subpath[: -len(".safetensors")] + ".json"
                try:
                    hf_hub_download(repo_id=repo_id, filename=meta_rel)
                except Exception:
                    pass
                return str(local_ckpt)
            base_dir = Path(
                snapshot_download(
                    repo_id=repo_id,
                    allow_patterns=[f"{subpath}/*"] if subpath else None,
                )
            ).resolve()
            resolved = (base_dir / subpath).resolve() if subpath else base_dir
            if subpath and base_dir not in resolved.parents and resolved != base_dir:
                raise ValueError(f"Subpath {subpath!r} escaped snapshot root {base_dir}")
            return str(resolved)

    if _looks_like_hf_repo_id(raw):
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(repo_id=raw)
        return str(Path(local_dir).resolve())

    return str(cand)


@dataclass
class ErgoLoopRuntimeConfig:
    loop_dir: str                    # Resolved path, or "zero" for synthetic identity adapter
    depth: Optional[int] = None      # None -> use bundle's trained `passes` (or 2 for "zero")
    zero: bool = False               # Force zero gates & zero LoRA-B (Gate 0 bitwise check)
    cd_omega: float = 0.0            # LoopCD-Hidden extrapolation strength (>= 0)
    cd_ref: str = "prev"             # "prev" (s_{T-2}) or "first" (s_0)
    cd_rms_match: bool = True        # Match RMS back to s_{T-1}
    cd_outlier_thresh: float = 0.0   # Optional massive-outlier channel preservation threshold
    cd_thinking: bool = True         # Engine-wide toggle gating LoopCD-Hidden
    anchor_only: bool = False        # Zero gs and state-reading a[:D] in WorkspaceEntry
    core_start: Optional[int] = None # Optional override (used by "zero" or single-file ckpts)
    core_end: Optional[int] = None   # Optional override
    clamp_pass_idx: Optional[int] = None
    think_start_token_id: Optional[int] = None
    think_end_token_id: Optional[int] = None

    def effective_depth(self, bundle_passes: int, bundle_control: bool = False) -> int:
        if self.depth is not None:
            return int(self.depth)
        if bundle_control:
            return 1
        return max(1, int(bundle_passes))

    def validate(self) -> ErgoLoopRuntimeConfig:
        if self.depth is not None and self.depth < 1:
            raise ValueError(f"ERGO_LOOP_DEPTH must be >= 1, got {self.depth}")
        if self.cd_ref not in ("prev", "first"):
            raise ValueError(f"ERGO_LOOP_CD_REF must be 'prev' or 'first', got {self.cd_ref!r}")
        if not math.isfinite(self.cd_omega) or self.cd_omega < 0.0:
            raise ValueError(f"ERGO_LOOP_CD_OMEGA must be finite and >= 0, got {self.cd_omega!r}")
        if not math.isfinite(self.cd_outlier_thresh) or self.cd_outlier_thresh < 0.0:
            raise ValueError(
                f"ERGO_LOOP_CD_OUTLIER_THRESH must be finite and >= 0, got {self.cd_outlier_thresh!r}"
            )
        if (self.core_start is None) ^ (self.core_end is None):
            raise ValueError(
                "ERGO_LOOP_CORE_START and ERGO_LOOP_CORE_END must be set together when overriding core span."
            )
        if self.core_start is not None and self.core_end is not None:
            if self.core_start < 0 or self.core_start >= self.core_end:
                raise ValueError(
                    f"Invalid loop core span [{self.core_start}, {self.core_end}); expected 0 <= start < end"
                )
        return self

    @classmethod
    def from_env_and_hf(
        cls,
        hf_config: Any = None,
        *,
        default_zero_if_explicit_arch: bool = False,
    ) -> Optional[ErgoLoopRuntimeConfig]:
        """Parse runtime config from environment variables and optional HF `config.looped_ergo`."""
        hf_raw: dict[str, Any] = {}
        if hf_config is not None:
            raw_obj = getattr(hf_config, "looped_ergo", None)
            if isinstance(raw_obj, dict):
                hf_raw = dict(raw_obj)

        raw_dir = _first_env("ERGO_LOOP_DIR", "VLLM_LOOPED_ERGO_CKPT", "VLLM_LOOPED_CKPT")
        if not raw_dir and hf_raw.get("loop_dir") is not None:
            raw_dir = str(hf_raw["loop_dir"])
        elif not raw_dir and hf_raw.get("ckpt_path") is not None:
            raw_dir = str(hf_raw["ckpt_path"])

        if not raw_dir:
            if default_zero_if_explicit_arch:
                raw_dir = "zero"
            else:
                return None
        elif raw_dir.strip().lower() in _DISABLED_SPECS:
            return None

        loop_dir = resolve_checkpoint_path(raw_dir)
        if not loop_dir:
            return None

        # Read optional sibling JSON if loop_dir is a single `.safetensors` file
        sibling_meta: dict[str, Any] = {}
        if loop_dir != "zero":
            p = Path(loop_dir)
            if p.is_file() and p.suffix == ".safetensors":
                mp = p.with_suffix(".json")
                if mp.is_file():
                    loaded_json = json.loads(mp.read_text())
                    sibling_meta = dict(loaded_json.get("loop_config", loaded_json))

        merged = dict(sibling_meta)
        merged.update(hf_raw)

        raw_depth = _first_env(
            "ERGO_LOOP_DEPTH",
            "VLLM_LOOPED_ERGO_DEPTH",
            "VLLM_LOOPED_NUM_PASSES",
        )
        if raw_depth:
            depth: Optional[int] = int(raw_depth)
        elif hf_raw.get("depth") is not None:
            depth = int(hf_raw["depth"])
        elif hf_raw.get("num_passes") is not None:
            depth = int(hf_raw["num_passes"])
        elif loop_dir == "zero":
            depth = 2
        else:
            depth = None

        env_zero = _first_env("ERGO_LOOP_ZERO", "VLLM_LOOPED_ERGO_ZERO")
        zero = (
            _coerce_bool(env_zero)
            if env_zero
            else _coerce_bool(merged.get("zero"), default=(loop_dir == "zero"))
        )

        raw_omega = _first_env(
            "ERGO_LOOP_CD_OMEGA",
            "VLLM_LOOPED_ERGO_CD_OMEGA",
            "VLLM_LOOPED_CD_OMEGA",
        )
        if raw_omega:
            cd_omega = float(raw_omega)
        elif merged.get("cd_omega") is not None:
            cd_omega = float(merged["cd_omega"])
        elif merged.get("loop_cd_omega") is not None:
            cd_omega = float(merged["loop_cd_omega"])
        else:
            cd_omega = 0.0

        raw_ref = _first_env(
            "ERGO_LOOP_CD_REF",
            "VLLM_LOOPED_ERGO_CD_REF",
            "VLLM_LOOPED_CD_REF",
        )
        if raw_ref:
            cd_ref = raw_ref.strip().lower()
        elif merged.get("cd_ref") is not None:
            cd_ref = str(merged["cd_ref"]).strip().lower()
        elif merged.get("loop_cd_ref") is not None:
            cd_ref = str(merged["loop_cd_ref"]).strip().lower()
        else:
            cd_ref = "prev"

        env_rms = _first_env("ERGO_LOOP_CD_RMS_MATCH", "VLLM_LOOPED_CD_RMS_MATCH")
        cd_rms_match = (
            _coerce_bool(env_rms, default=True)
            if env_rms
            else _coerce_bool(merged.get("loop_cd_rms_match"), default=True)
        )

        raw_outlier = _first_env(
            "ERGO_LOOP_CD_OUTLIER_THRESH",
            "VLLM_LOOPED_CD_OUTLIER_THRESH",
        )
        cd_outlier_thresh = (
            float(raw_outlier)
            if raw_outlier
            else float(merged["loop_cd_outlier_thresh"])
            if merged.get("loop_cd_outlier_thresh") is not None
            else 0.0
        )

        env_think = _first_env("ERGO_LOOP_THINKING", "VLLM_LOOPED_THINKING")
        cd_thinking = (
            _coerce_bool(env_think, default=True)
            if env_think
            else _coerce_bool(
                merged.get("loop_cd_thinking", merged.get("thinking")),
                default=True,
            )
        )

        env_anc = _first_env("ERGO_LOOP_ANCHOR_ONLY", "VLLM_LOOPED_ERGO_ANCHOR_ONLY")
        anchor_only = (
            _coerce_bool(env_anc, default=False)
            if env_anc
            else _coerce_bool(merged.get("anchor_only"), default=False)
        )

        core_start = _parse_optional_int(
            _first_env("ERGO_LOOP_CORE_START", "VLLM_LOOPED_ERGO_CORE_START"),
            int(merged["core_start"]) if merged.get("core_start") is not None else None,
        )
        core_end = _parse_optional_int(
            _first_env("ERGO_LOOP_CORE_END", "VLLM_LOOPED_ERGO_CORE_END"),
            int(merged["core_end"]) if merged.get("core_end") is not None else None,
        )

        clamp_pass_idx = _parse_optional_int(
            _first_env("ERGO_LOOP_CLAMP_PASS_IDX", "VLLM_LOOPED_CLAMP_PASS_IDX"),
            int(merged["clamp_pass_idx"]) if merged.get("clamp_pass_idx") is not None else None,
        )
        think_start_id = _parse_optional_int(
            _first_env("ERGO_LOOP_THINK_START_ID", "VLLM_LOOPED_THINK_START_ID"),
            int(merged["think_start_token_id"]) if merged.get("think_start_token_id") is not None else None,
        )
        think_end_id = _parse_optional_int(
            _first_env("ERGO_LOOP_THINK_END_ID", "VLLM_LOOPED_THINK_END_ID"),
            int(merged["think_end_token_id"]) if merged.get("think_end_token_id") is not None else None,
        )

        cfg = cls(
            loop_dir=loop_dir,
            depth=depth,
            zero=zero,
            cd_omega=cd_omega,
            cd_ref=cd_ref,
            cd_rms_match=cd_rms_match,
            cd_outlier_thresh=cd_outlier_thresh,
            cd_thinking=cd_thinking,
            anchor_only=anchor_only,
            core_start=core_start,
            core_end=core_end,
            clamp_pass_idx=clamp_pass_idx,
            think_start_token_id=think_start_id,
            think_end_token_id=think_end_id,
        )
        return cfg.validate()

    def with_core_defaults(self, core_start: int, core_end: int) -> ErgoLoopRuntimeConfig:
        if self.core_start is not None and self.core_end is not None:
            return self
        return replace(self, core_start=int(core_start), core_end=int(core_end)).validate()
