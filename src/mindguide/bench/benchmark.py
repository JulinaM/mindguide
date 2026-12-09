"""In-process inference benchmarks for one backend config.

    python -m mindguide.bench.benchmark --config configs/inference/hf_bf16.yaml --tests latency throughput context

Writes reports/phase2/<config-name>.json. Methodology (kept identical across backends):
  * same prompts (data/bench/prompts.json), greedy decoding, fixed output length (EOS ignored)
  * warm-up runs are discarded; peak GPU memory is reset before each test
  * latency: batch size 1, per prompt-length bucket -> TTFT, ITL, end-to-end, tokens/s, p50/p95
  * throughput: static batches of B requests -> output tokens/s and requests/s vs batch size
  * context: synthetic prompts of increasing length -> prefill time and peak memory vs KV-cache estimate
  * TTFT: HF streams tokens, so TTFT is the first streamed token. The vLLM offline engine does not stream, so
    TTFT there is the latency of a 1-token request on the same prompt (prefill + first decode step), and
    ITL = (latency - TTFT) / (tokens - 1). The load test measures vLLM's streamed TTFT directly.

Use --quick for a ~5 minute dry run (tiny sweeps, results in reports/phase2/smoke/) before the full job.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

from mindguide.bench.prompts import load_prompts
from mindguide.config import load_yaml, repo_path
from mindguide.eval.metrics import percentile


def gpu_mem():
    """(allocated_peak_gb, reserved_peak_gb) from torch, or nvidia-smi used memory for vLLM."""
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1e9, 3)


def mem(be):
    # vLLM runs the engine in a separate process and pre-allocates memory, so torch's stats in this
    # process don't see it; fall back to nvidia-smi (whole-GPU used memory) for vLLM.
    return nvidia_smi_used_gb() if be.name == "vllm" else gpu_mem()


def reset_peak():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def nvidia_smi_used_gb() -> float | None:
    import subprocess

    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      text=True)
        return round(float(out.splitlines()[0]) / 1024, 3)
    except Exception:
        return None


def kv_cache_bytes_per_token(model_id: str, dtype_bytes: int = 2) -> int:
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(model_id)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    kv_heads = getattr(c, "num_key_value_heads", c.num_attention_heads)
    return 2 * c.num_hidden_layers * kv_heads * head_dim * dtype_bytes  # K and V


def with_ttft(be, msgs, **kw):
    """generate() plus a TTFT for backends that cannot stream (vLLM offline): 1-token request latency."""
    r = be.generate(msgs, **kw)
    if r.ttft_s is None:
        r.ttft_s = be.generate(msgs, max_new_tokens=1, fixed_length=True).latency_s
        r.extra["ttft_method"] = "1-token latency"
        r.extra["itl_s"] = (r.latency_s - r.ttft_s) / max(r.completion_tokens - 1, 1)
    return r


QUICK = {"out_tokens": 64, "latency": {"n": 3, "warmup": 1}, "throughput": {"batch_sizes": [1, 8]},
         "context": {"lengths": [512, 2048]}, "load_test": {"concurrency": [1, 4], "requests_per_level": 8}}


def test_latency(be, prompts, n: int, out_tokens: int, warmup: int) -> dict:
    res = {}
    for bucket in ("short", "rag", "long"):
        msgs = prompts["sets"][bucket]
        for m in msgs[:warmup]:
            be.generate(m, max_new_tokens=16, fixed_length=True)
        reset_peak()
        runs = [with_ttft(be, m, max_new_tokens=out_tokens, fixed_length=True) for m in msgs[:n]]
        lat = [r.latency_s for r in runs]
        ttft = [r.ttft_s for r in runs if r.ttft_s is not None]
        itl = [r.extra.get("itl_s") for r in runs if r.extra.get("itl_s") is not None]
        res[bucket] = {
            "n": len(runs),
            "ttft_method": runs[0].extra.get("ttft_method", "streamed") if runs else None,
            "prompt_tokens_mean": round(statistics.fmean(r.prompt_tokens for r in runs), 1),
            "completion_tokens_mean": round(statistics.fmean(r.completion_tokens for r in runs), 1),
            "latency_s_p50": percentile(lat, 50), "latency_s_p95": percentile(lat, 95),
            "ttft_s_p50": percentile(ttft, 50) if ttft else None, "ttft_s_p95": percentile(ttft, 95) if ttft else None,
            "itl_ms_p50": round(percentile(itl, 50) * 1000, 2) if itl else None,
            "tokens_per_s_mean": round(statistics.fmean(r.completion_tokens / r.latency_s for r in runs), 1),
            "peak_mem_gb": mem(be),
        }
        print(f"latency[{bucket}] {res[bucket]}", flush=True)
    return res


def test_throughput(be, prompts, batch_sizes, out_tokens: int, bucket: str = "rag") -> dict:
    pool = prompts["sets"][bucket]
    res = {}
    for b in batch_sizes:
        batch = [pool[i % len(pool)] for i in range(b)]
        try:
            be.generate_batch(batch[: min(b, 2)], max_new_tokens=8, fixed_length=True)  # warm-up
            reset_peak()
            r = be.generate_batch(batch, max_new_tokens=out_tokens, fixed_length=True)
        except Exception as e:  # typically CUDA OOM at large batch on HF
            res[str(b)] = {"error": type(e).__name__ + ": " + str(e)[:200]}
            print(f"throughput[b={b}] FAILED {e}", flush=True)
            _free()
            continue
        res[str(b)] = {
            "latency_s": round(r["latency_s"], 3),
            "output_tokens_per_s": round(r["completion_tokens"] / r["latency_s"], 1),
            "requests_per_s": round(b / r["latency_s"], 3),
            "peak_mem_gb": mem(be),
        }
        print(f"throughput[b={b}] {res[str(b)]}", flush=True)
    return res


def _free():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_context(be, prompts, lengths, model_id: str) -> dict:
    tok = be.tokenizer
    filler_ids = tok(prompts["filler"], add_special_tokens=False)["input_ids"]
    per_tok = kv_cache_bytes_per_token(model_id)
    res = {"kv_cache_bytes_per_token": per_tok}
    for L in lengths:
        if L > len(filler_ids):
            break
        ctx = tok.decode(filler_ids[:L])
        msgs = [{"role": "system", "content": "Answer using the text."},
                {"role": "user", "content": ctx + "\n\nSummarize the text above in one sentence."}]
        try:
            be.generate(msgs, max_new_tokens=4, fixed_length=True)  # warm-up at this shape
            reset_peak()
            r = with_ttft(be, msgs, max_new_tokens=32, fixed_length=True)
        except Exception as e:
            res[str(L)] = {"error": type(e).__name__ + ": " + str(e)[:200]}
            _free()
            continue
        res[str(L)] = {
            "prompt_tokens": r.prompt_tokens,
            "ttft_s": round(r.ttft_s, 4) if r.ttft_s else None,
            "latency_s": round(r.latency_s, 3),
            "kv_cache_est_gb": round(per_tok * (r.prompt_tokens + 32) / 1e9, 4),
            "peak_mem_gb": mem(be),
        }
        print(f"context[{L}] {res[str(L)]}", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bench-config", default="configs/bench.yaml")
    ap.add_argument("--tests", nargs="+", default=["latency", "throughput", "context"])
    ap.add_argument("--out-dir", default=None, help="default reports/phase2 (reports/phase2/smoke with --quick)")
    ap.add_argument("--quick", action="store_true", help="tiny sweeps to check the job works end to end")
    args = ap.parse_args(argv)
    args.out_dir = args.out_dir or ("reports/phase2/smoke" if args.quick else "reports/phase2")

    import torch

    from mindguide.inference.generate import load_backend

    bc = load_yaml(args.bench_config)
    if args.quick:
        bc = {**bc, **QUICK}
    prompts = load_prompts(bc["prompts_file"])
    name = Path(args.config).stem
    reset_peak()
    smi_before = nvidia_smi_used_gb()
    be = load_backend(args.config)
    result = {
        "config": name, "config_file": args.config, "backend": be.name, "model_id": be.model_id,
        "quantization": be.quantization, "host": platform.node(),
        "prefix_caching": getattr(be, "enable_prefix_caching", False),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "load_time_s": round(be.load_time_s, 2),
        "weights_mem_gb": gpu_mem() if be.name == "hf" else None,
        # vLLM pre-allocates gpu_memory_utilization of the GPU for weights + KV cache, so torch's
        # allocator stats don't see it; record what nvidia-smi shows instead.
        "smi_used_gb_after_load": nvidia_smi_used_gb(), "smi_used_gb_before_load": smi_before,
        "bench_config": bc,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        import subprocess

        result["commit"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        pass
    if "latency" in args.tests:
        result["latency"] = test_latency(be, prompts, bc["latency"]["n"], bc["out_tokens"], bc["latency"]["warmup"])
    if "throughput" in args.tests:
        result["throughput"] = test_throughput(be, prompts, bc["throughput"]["batch_sizes"], bc["out_tokens"])
    if "context" in args.tests:
        result["context"] = test_context(be, prompts, bc["context"]["lengths"], be.model_id)
    out = repo_path(args.out_dir) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
