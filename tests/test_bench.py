"""Bench tooling tests on synthetic fixtures (no GPU). Numbers here are made up for testing only."""
import asyncio
import json

import httpx

from mindguide.bench import load_test, report


def _sse(chunks):
    lines = []
    for c in chunks:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": c}}]}))
    lines.append("data: " + json.dumps({"choices": [], "usage": {"completion_tokens": 5}}))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def test_one_request_parses_stream():
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=_sse(["Hi", " there", "!"])))

    async def go():
        async with httpx.AsyncClient(transport=transport) as c:
            return await load_test.one_request(c, "http://x", "m", [{"role": "user", "content": "q"}], 5)

    r = asyncio.run(go())
    assert r["completion_tokens"] == 5 and r["ttft_s"] is not None and r["latency_s"] >= r["ttft_s"]


def test_report_builds_tables_and_charts(tmp_path):
    bc = {"out_tokens": 256}
    for name, tps in [("hf_bf16", [30, 55, 100]), ("vllm_bf16", [90, 170, 320])]:
        (tmp_path / f"{name}.json").write_text(json.dumps({
            "config": name, "backend": name.split("_")[0], "model_id": "m", "gpu": "g", "commit": "c",
            "load_time_s": 1.0, "weights_mem_gb": 6.0, "smi_used_gb_after_load": 7.0, "bench_config": bc,
            "latency": {"rag": {"prompt_tokens_mean": 1000, "ttft_s_p50": 0.05, "itl_ms_p50": 30.0,
                                "latency_s_p50": 8.0, "latency_s_p95": 9.0, "tokens_per_s_mean": 31.0}},
            "throughput": {str(b): {"output_tokens_per_s": t} for b, t in zip([1, 2, 4], tps)} | {"8": {"error": "OOM"}},
            "context": {"kv_cache_bytes_per_token": 36864,
                        "1024": {"prompt_tokens": 1030, "ttft_s": 0.05, "latency_s": 1.0, "kv_cache_est_gb": 0.04, "peak_mem_gb": 6.2}},
        }))
    (tmp_path / "load_vllm_bf16.json").write_text(json.dumps({"levels": [
        {"concurrency": c, "requests_per_s": c * 0.3, "output_tokens_per_s": c * 80.0, "ttft_s_p50": 0.05,
         "ttft_s_p95": 0.1 * c, "itl_ms_p50": 12.0, "latency_s_p95": 4.0} for c in (1, 2, 4)]}))
    report.main(["--dir", str(tmp_path)])
    md = (tmp_path / "summary.md").read_text()
    assert "| hf_bf16 | rag |" in md and "OOM" in md and "| vllm_bf16 | 4 |" in md
    assert (tmp_path / "throughput_vs_batch.png").exists() and (tmp_path / "load_ttft_p95.png").exists()


def test_with_ttft_probes_non_streaming_backend():
    from mindguide.bench.benchmark import with_ttft
    from mindguide.inference.backends.base import GenerationResult

    class NoStream:  # like the vLLM offline engine: no TTFT from generate()
        def generate(self, msgs, max_new_tokens=8, **kw):
            return GenerationResult("x", 100, max_new_tokens, 0.02 + 0.01 * max_new_tokens, None)

    r = with_ttft(NoStream(), [{"role": "user", "content": "q"}], max_new_tokens=11)
    assert abs(r.ttft_s - 0.03) < 1e-9 and r.extra["ttft_method"] == "1-token latency"
    assert abs(r.extra["itl_s"] - (0.13 - 0.03) / 10) < 1e-9


VLLM_LOG = """INFO 12-08 15:58:01 [gpu_model_runner.py:2050] Model loading took 5.7915 GiB memory and 31.20 seconds
INFO 12-08 15:58:40 [gpu_worker.py:290] Available KV cache memory: 26.41 GiB
INFO 12-08 15:58:40 [kv_cache_utils.py:1001] GPU KV cache size: 769,280 tokens
INFO 12-08 15:58:40 [kv_cache_utils.py:1005] Maximum concurrency for 8,192 tokens per request: 93.91x
"""


def test_parse_vllm_log_and_merge(tmp_path):
    from mindguide.bench.vllm_mem import merge, parse_vllm_log

    v = parse_vllm_log(VLLM_LOG)
    assert v["vllm_kv_cache_tokens"] == 769280 and v["vllm_max_concurrency"] == 93.91
    assert abs(v["vllm_weights_gb"] - 6.219) < 0.01 and abs(v["vllm_kv_cache_gb"] - 28.357) < 0.01
    assert parse_vllm_log("nothing here")["vllm_weights_gb"] is None
    log, js = tmp_path / "v.log", tmp_path / "vllm_bf16.json"
    log.write_text(VLLM_LOG)
    js.write_text(json.dumps({"config": "vllm_bf16"}))
    merge(log, js)
    assert json.loads(js.read_text())["memory"]["vllm_kv_cache_tokens"] == 769280


def test_report_shows_vllm_memory(tmp_path):
    from mindguide.bench.vllm_mem import parse_vllm_log

    base = {"model_id": "m", "gpu": "g", "commit": "c", "bench_config": {"out_tokens": 64}, "load_time_s": 1.0}
    (tmp_path / "hf_bf16.json").write_text(json.dumps({**base, "backend": "hf", "weights_mem_gb": 6.17,
                                                       "smi_used_gb_after_load": 6.24}))
    (tmp_path / "vllm_bf16.json").write_text(json.dumps({**base, "backend": "vllm", "smi_used_gb_after_load": 33.8,
                                                         "memory": parse_vllm_log(VLLM_LOG),
                                                         "context": {"512": {"prompt_tokens": 541, "ttft_s": 0.01,
                                                                             "latency_s": 0.2, "kv_cache_est_gb": 0.02,
                                                                             "peak_mem_gb": 34.1}}}))
    report.main(["--dir", str(tmp_path)])
    md = (tmp_path / "summary.md").read_text()
    assert "| vllm_bf16 | 1.00 | 6.22 | 28.36 | 769,280 | 33.80 |" in md
    assert "| hf_bf16 | 1.00 | 6.17 | – | – | 6.24 |" in md
    assert "– (pre-allocated)" in md
