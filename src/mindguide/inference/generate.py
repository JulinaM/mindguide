from __future__ import annotations

from mindguide.config import load_yaml


def load_backend(config_path: str = "configs/inference.yaml"):
    cfg = load_yaml(config_path)
    backend = cfg.get("backend", "hf")
    if backend == "hf":
        from mindguide.inference.backends.hf import HFBackend

        return HFBackend(
            model_id=cfg["model_id"],
            dtype=cfg.get("dtype", "bfloat16"),
            attn_implementation=cfg.get("attn_implementation", "sdpa"),
            generation=cfg.get("generation"),
        )
    # Phase 2 adds: "vllm", "hf_4bit", "hf_8bit"
    raise ValueError(f"Unknown backend: {backend}")
