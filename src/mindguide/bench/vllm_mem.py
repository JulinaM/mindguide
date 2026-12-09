"""Pull vLLM's real memory split out of its startup log and merge it into a benchmark result JSON.

vLLM reserves `gpu_memory_utilization` of the GPU up front, so nvidia-smi shows ~34 GB for every vLLM config.
The startup log says what that reservation holds: model weights, and the KV cache (GiB and capacity in tokens).

    python -m mindguide.bench.vllm_mem --log logs/vllm-vllm_awq-123.log --into reports/phase2/vllm_awq.json

Log lines differ a little between vLLM versions, so each pattern is optional; missing values stay null.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

GIB = 1024**3 / 1e9  # GiB -> GB, to match the GB used everywhere else in the report

_PATTERNS = {
    "vllm_weights_gb": (r"Model loading took ([\d.]+)\s*GiB", lambda m: round(float(m) * GIB, 3)),
    "vllm_kv_cache_gb": (r"Available KV cache memory:\s*([\d.]+)\s*GiB", lambda m: round(float(m) * GIB, 3)),
    "vllm_kv_cache_tokens": (r"GPU KV cache size:\s*([\d,]+)\s*tokens", lambda m: int(m.replace(",", ""))),
    "vllm_max_concurrency": (r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x",
                             lambda m: round(float(m), 2)),
}


def parse_vllm_log(text: str) -> dict:
    """Return the first match of each pattern (one engine per log), or None when a line is absent."""
    out = {}
    for key, (pat, conv) in _PATTERNS.items():
        m = re.search(pat, text)
        out[key] = conv(m.group(1)) if m else None
    return out


def merge(log_path: str | Path, json_path: str | Path) -> dict:
    vals = parse_vllm_log(Path(log_path).read_text(errors="replace"))
    p = Path(json_path)
    data = json.loads(p.read_text())
    data.setdefault("memory", {}).update(vals)
    p.write_text(json.dumps(data, indent=2))
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--into", required=True, help="benchmark or load-test JSON to update")
    a = ap.parse_args(argv)
    print(f"{a.into}: {merge(a.log, a.into)}")


if __name__ == "__main__":
    main()
