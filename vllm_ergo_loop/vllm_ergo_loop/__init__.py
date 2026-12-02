"""Zero-fork vLLM general plugin for Looped Amazon Ergo (`ErgoForCausalLM`).

Entry point registered under `vllm.general_plugins`:
  1. Registers `LoopedErgoForCausalLM` lazily in `vllm.ModelRegistry`, along with a
     `LoopedErgoForCausalLMConfig` wrapper in `MODELS_CONFIG_MAP` that preserves
     `tokenizer_mode = "ergo"` and `ErgoStrictThinkingLogitsProcessor` under
     `--hf-overrides '{"architectures":["LoopedErgoForCausalLM"]}'`.
  2. Installs a zero-import lazy `__getattr__` hook on `vllm.models.ergo` without
     importing CUDA/Triton or performing Hugging Face Hub downloads in parent API
     processes. In GPU workers, `ErgoForCausalLM` checks both `ERGO_LOOP_*` env vars
     AND `hf_config.looped_ergo` (`config.json` / `--hf-overrides`), delegating with
     zero overhead to stock `ErgoModel.forward` when neither is configured.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from typing import Any

logger = logging.getLogger("vllm_ergo_loop")

_REGISTERED = False


def _has_upstream_ergo() -> bool:
    if "vllm.models.ergo" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("vllm.models.ergo") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _register_looped_ergo_model_config() -> None:
    try:
        from vllm.model_executor.models import config as models_cfg_mod

        cfg_map = getattr(models_cfg_mod, "MODELS_CONFIG_MAP", None)
        if not isinstance(cfg_map, dict) or "ErgoForCausalLM" not in cfg_map:
            return
        if "LoopedErgoForCausalLM" in cfg_map:
            return
        base_cfg_cls = cfg_map["ErgoForCausalLM"]

        class LoopedErgoForCausalLMConfig(base_cfg_cls):  # type: ignore[misc,valid-type]
            @staticmethod
            def verify_and_update_model_config(model_config: Any) -> None:
                if getattr(model_config, "tokenizer_mode", None) == "auto":
                    model_config.tokenizer_mode = "ergo"
                base_cfg_cls.verify_and_update_model_config(model_config)

        cfg_map["LoopedErgoForCausalLM"] = LoopedErgoForCausalLMConfig
    except Exception:
        pass


def register() -> None:
    """vLLM general plugin entry point (100% lazy & fork/spawn-safe in parent & worker processes)."""
    global _REGISTERED
    if _REGISTERED:
        return

    try:
        from vllm import ModelRegistry
    except ImportError:
        return

    if not _has_upstream_ergo():
        logger.debug(
            "vllm_ergo_loop: upstream vllm.models.ergo not present in this vLLM build; "
            "skipping Ergo registration."
        )
        return

    _REGISTERED = True

    # 1. Register explicit `LoopedErgoForCausalLM` lazily via string import
    ModelRegistry.register_model(
        "LoopedErgoForCausalLM",
        "vllm_ergo_loop.modeling:LoopedErgoForCausalLM",
    )
    _register_looped_ergo_model_config()

    # 2. Always install the lightweight lazy hook on `vllm.models.ergo` (zero CUDA/Triton
    # imports and zero network calls in parent processes; supports both `ERGO_LOOP_*` env
    # vars and `config.json` / `--hf-overrides '{"looped_ergo": ...}'` in GPU workers).
    import vllm.models.ergo as ergo_pkg

    if "vllm.models.ergo.nvidia.model" in sys.modules:
        from .modeling import install_ergo_patch

        install_ergo_patch()
        return

    if ergo_pkg.__dict__.get("_ergo_loop_getattr_hooked", False):
        return

    orig_getattr = ergo_pkg.__dict__.get("__getattr__")

    def _hooked_ergo_getattr(name: str) -> Any:
        if name == "ErgoForCausalLM":
            from .modeling import install_ergo_patch

            install_ergo_patch()
            from vllm.models.ergo.nvidia import model as ergo_nvidia_model

            return ergo_nvidia_model.ErgoForCausalLM
        if orig_getattr is not None:
            return orig_getattr(name)
        raise AttributeError(f"module {ergo_pkg.__name__!r} has no attribute {name!r}")

    ergo_pkg.__getattr__ = _hooked_ergo_getattr  # type: ignore[attr-defined]
    ergo_pkg._ergo_loop_getattr_hooked = True  # type: ignore[attr-defined]
