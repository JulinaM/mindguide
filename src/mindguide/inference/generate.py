from __future__ import annotations

from mindguide.config import load_yaml


def load_backend(config_path: str = "configs/inference.yaml", **overrides):
    """Build a backend from an inference config. Keys other than `backend` are passed through."""
    cfg = {**load_yaml(config_path), **overrides}
    backend = cfg.pop("backend", "hf")
    if backend == "hf":
        from mindguide.inference.backends.hf import HFBackend

        return HFBackend(**cfg)
    if backend == "vllm":
        from mindguide.inference.backends.vllm_backend import VLLMBackend

        return VLLMBackend(**cfg)
    raise ValueError(f"Unknown backend: {backend}")
