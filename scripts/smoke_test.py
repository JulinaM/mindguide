"""Phase 0 smoke test: verify the A100, load Qwen, generate, record baseline numbers.

Works on both A100 40GB and 80GB (Qwen2.5-3B in bf16 needs ~7 GB). The detected VRAM is saved so
Phase 2 can size vLLM's gpu_memory_utilization and max batch.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch

from mindguide.inference.generate import load_backend

PROMPTS = [
    "What are some common signs of stress, and what are a few healthy ways to cope with it?",
    "Can you explain what cognitive behavioral therapy is in simple terms?",
    "How much sleep do adults typically need, and what habits help with better sleep?",
]


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"cuda": False}
    p = torch.cuda.get_device_properties(0)
    total_gb = p.total_memory / 1024**3
    return {
        "cuda": True,
        "name": p.name,
        "total_vram_gb": round(total_gb, 1),
        "a100_variant": ("80GB" if total_gb > 60 else "40GB") if "A100" in p.name else None,
        "compute_capability": f"{p.major}.{p.minor}",
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/inference.yaml")
    ap.add_argument("--out", default="reports/phase0/smoke_test.json")
    args = ap.parse_args()

    info = gpu_info()
    print(json.dumps(info, indent=2))
    if not info["cuda"]:
        raise SystemExit("No CUDA GPU visible. Did the job request --gres=gpu?")

    torch.cuda.reset_peak_memory_stats()
    backend = load_backend(args.config)
    mem_after_load = torch.cuda.max_memory_allocated() / 1024**3
    print(f"model load: {backend.load_time_s:.1f}s, weights mem {mem_after_load:.2f} GB")

    backend.generate([{"role": "user", "content": "Hello"}], max_new_tokens=8)  # warm-up
    runs = []
    for p in PROMPTS:
        r = backend.generate([{"role": "user", "content": p}], max_new_tokens=256)
        runs.append({"prompt": p, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                     "ttft_s": round(r.ttft_s or 0, 4), "latency_s": round(r.latency_s, 3),
                     "tokens_per_s": round(r.tokens_per_s, 1), "response": r.text})
        print(f"\n--- {p}\n{r.text[:400]}...\n[{r.completion_tokens} tok, TTFT {r.ttft_s:.3f}s, "
              f"{r.tokens_per_s:.1f} tok/s]")

    result = {
        "host": platform.node(), "gpu": info, "model_id": backend.model_id,
        "load_time_s": round(backend.load_time_s, 2),
        "weights_mem_gb": round(mem_after_load, 2),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "runs": runs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
