"""Concurrent load test against any OpenAI-compatible /v1/chat/completions server (vLLM or hf_server).

    python -m mindguide.bench.load_test --url http://localhost:8001 --name vllm_bf16

For each concurrency level C, keeps C requests in flight until `requests_per_level` have completed, using the
RAG prompt bucket. Streaming is used to timestamp the first token (TTFT) and each chunk (inter-token latency).
Writes reports/phase2/load_<name>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

from mindguide.bench.prompts import load_prompts
from mindguide.config import load_yaml, repo_path
from mindguide.eval.metrics import percentile


async def one_request(client: httpx.AsyncClient, url: str, model: str, messages, out_tokens: int) -> dict:
    payload = {"model": model, "messages": messages, "max_tokens": out_tokens, "temperature": 0.0,
               "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    stamps, usage = [], None
    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                if ch.get("delta", {}).get("content"):
                    stamps.append(time.perf_counter() - t0)
    total = time.perf_counter() - t0
    n_out = (usage or {}).get("completion_tokens") or len(stamps)
    ttft = stamps[0] if stamps else None
    return {"latency_s": total, "ttft_s": ttft, "completion_tokens": n_out,
            "itl_s": (total - ttft) / max(n_out - 1, 1) if ttft is not None else None}


async def run_level(url, model, prompts, conc, n_req, out_tokens):
    queue = list(range(n_req))
    results = []
    limits = httpx.Limits(max_connections=conc + 4, max_keepalive_connections=conc + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0), limits=limits) as client:
        async def worker():
            while queue:
                i = queue.pop()
                results.append(await one_request(client, url, model, prompts[i % len(prompts)], out_tokens))
        t0 = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(conc)])
        wall = time.perf_counter() - t0
    lat = [r["latency_s"] for r in results]
    ttft = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    itl = [r["itl_s"] for r in results if r["itl_s"] is not None]
    toks = sum(r["completion_tokens"] for r in results)
    return {"concurrency": conc, "n": len(results), "wall_s": round(wall, 2),
            "requests_per_s": round(len(results) / wall, 3), "output_tokens_per_s": round(toks / wall, 1),
            "latency_s_p50": percentile(lat, 50), "latency_s_p95": percentile(lat, 95),
            "ttft_s_p50": percentile(ttft, 50), "ttft_s_p95": percentile(ttft, 95),
            "itl_ms_p50": round(percentile(itl, 50) * 1000, 2), "itl_ms_p95": round(percentile(itl, 95) * 1000, 2)}


async def wait_ready(url: str, timeout_s: int = 900) -> str:
    t0 = time.time()
    async with httpx.AsyncClient(timeout=10) as c:
        while time.time() - t0 < timeout_s:
            try:
                r = await c.get(f"{url}/v1/models")
                if r.status_code == 200:
                    return r.json()["data"][0]["id"]
            except httpx.HTTPError:
                pass
            await asyncio.sleep(5)
    raise TimeoutError(f"server at {url} not ready after {timeout_s}s")


async def amain(args):
    bc = load_yaml(args.bench_config)
    if args.quick:
        from mindguide.bench.benchmark import QUICK

        bc = {**bc, **QUICK}
        args.out_dir = args.out_dir if args.out_dir != "reports/phase2" else "reports/phase2/smoke"
    prompts = load_prompts(bc["prompts_file"])["sets"]["rag"]
    model = await wait_ready(args.url)
    lt = bc["load_test"]
    await run_level(args.url, model, prompts, 2, 4, 16)  # warm-up
    levels = []
    for c in args.concurrency or lt["concurrency"]:
        res = await run_level(args.url, model, prompts, c, max(lt["requests_per_level"], c), bc["out_tokens"])
        print(res, flush=True)
        levels.append(res)
    out = repo_path(args.out_dir) / f"load_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"name": args.name, "model": model, "out_tokens": bc["out_tokens"],
                               "prompt_bucket": "rag", "prefix_caching": args.prefix_caching,
                               "levels": levels}, indent=2))
    print(f"saved {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--name", required=True)
    ap.add_argument("--bench-config", default="configs/bench.yaml")
    ap.add_argument("--concurrency", type=int, nargs="*")
    ap.add_argument("--out-dir", default="reports/phase2")
    ap.add_argument("--prefix-caching", choices=["on", "off", "n/a"], default="n/a",
                    help="recorded in the result; set to match how the server was started")
    ap.add_argument("--quick", action="store_true", help="tiny sweep, results in reports/phase2/smoke/")
    asyncio.run(amain(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
