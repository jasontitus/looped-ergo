"""vLLM `worker_extension_cls` for live adapter hot-reloading, `LoopCD-Hidden` sweeps,
and spawned-worker loop verification.

Importing this module in spawned vLLM `EngineCore` / `MultiprocExecutor` workers also
triggers `vllm_ergo_loop.register()` automatically even when running from a source
checkout via `PYTHONPATH` without `pip install -e`.
"""

from __future__ import annotations

from typing import Any

from . import register as _register_plugin

_register_plugin()


class LoopedErgoWorkerExtension:
    """Mixin injected into vLLM's GPU Worker by `worker_extension_cls`."""

    def _get_looped_ergo_model(self) -> Any:
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None)
        if model is None:
            raise RuntimeError("LoopedErgoWorkerExtension: worker has no loaded model")
        return model

    def get_loop_status(self) -> dict[str, Any]:
        model = self._get_looped_ergo_model()
        inner = getattr(model, "model", model)
        cfg = getattr(inner, "_ergo_loop_cfg", None)
        bundle = getattr(inner, "_ergo_loop_bundle", None)
        return {
            "active": cfg is not None and bundle is not None,
            "bound": bool(getattr(inner, "_ergo_loop_bound", False)),
            "depth": int(getattr(inner, "_ergo_loop_depth", 1)),
            "format": getattr(bundle, "format_name", None) if bundle is not None else None,
            "core": (
                [int(bundle.core_start), int(bundle.core_end)]
                if bundle is not None
                else None
            ),
            "cd_omega": (
                float(inner.cd_omega_buf.item())
                if hasattr(inner, "cd_omega_buf") and not inner.cd_omega_buf.is_meta
                else 0.0
            ),
        }

    def reload_loop_adapters(self, ckpt_path: str) -> str:
        model = self._get_looped_ergo_model()
        return model.reload_loop_adapters(ckpt_path)

    def set_loop_cd_omega(self, omega: float) -> float:
        model = self._get_looped_ergo_model()
        return model.set_loop_cd_omega(omega)

    def set_loop_cd_thinking(self, thinking: bool = True) -> bool:
        model = self._get_looped_ergo_model()
        return model.set_loop_cd_thinking(thinking)
