"""Aggregate reports/phase2/*.json into summary.md + PNG charts.

    python -m mindguide.bench.report
Charts are static (for the README); the markdown tables are the accessible table view of the same data.
"""
from __future__ import annotations

import argparse
import json

from mindguide.config import repo_path

ORDER = ["hf_bf16", "hf_8bit", "hf_4bit", "vllm_bf16", "vllm_gptq_int8", "vllm_awq"]
# Fixed categorical order (validated palette: CVD-separated; low contrast -> always direct-labeled + table)
COLORS = {"hf_bf16": "#257de0", "hf_8bit": "#f47230", "hf_4bit": "#00b894", "vllm_bf16": "#f2a600",
          "vllm_awq": "#ee7fac", "vllm_gptq_int8": "#8b5cf6", "hf_server": "#257de0"}
MARKERS = {"hf_bf16": "o", "hf_8bit": "s", "hf_4bit": "^", "vllm_bf16": "D", "vllm_awq": "v", "vllm_gptq_int8": "P", "hf_server": "o"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _fmt(v, nd=2):
    if v is None:
        return "–"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)


def _pow2_ticks(ax):
    from matplotlib.ticker import FuncFormatter, LogLocator

    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(LogLocator(base=2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}" if v >= 1 else ""))


def _save(fig, ax, path, made):
    import matplotlib.pyplot as plt

    if ax.get_lines():  # skip charts with no data
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        made.append(path.name)
    plt.close(fig)


def _line(ax, xs, ys, name):
    ax.plot(xs, ys, color=COLORS.get(name, MUTED), linewidth=2, marker=MARKERS.get(name, "o"), markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label=name)
    if xs:
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, color=TEXT)


def _headline(loads: dict, out_dir, made):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    panels = [("output_tokens_per_s", "Output throughput (tokens/s, log scale)", "{:,.0f}"),
              ("ttft_s_p95", "p95 time to first token (s, log scale)", "{:.3g} s")]
    labels = {"hf_server": "HF Transformers, one request at a time", "vllm_bf16": "vLLM, continuous batching"}
    for ax, (key, title, fmt) in zip(axes, panels):
        for name in ("hf_server", "vllm_bf16"):
            if name not in loads:
                continue
            lv = loads[name]["levels"]
            xs, ys = [l["concurrency"] for l in lv], [l[key] for l in lv]
            ax.plot(xs, ys, color=COLORS.get(name, MUTED), linewidth=2.2, marker=MARKERS.get(name, "o"),
                    markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=labels[name])
            ax.annotate(fmt.format(ys[-1]), (xs[-1], ys[-1]), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        _pow2_ticks(ax)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        _style(ax, title, "concurrent users", "")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Serving Qwen2.5-3B on one A100 40GB: RAG prompts (~1.1k tokens), 256 output tokens",
                 x=0.01, ha="left", fontsize=11, color=MUTED)
    fig.tight_layout()
    path = out_dir / "headline_serving.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(path.name)


def charts(runs: dict, loads: dict, out_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping charts")
        return []
    made = []
    # 1. throughput vs batch size (in-process)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, r in runs.items():
        tp = r.get("throughput", {})
        pts = sorted((int(b), v["output_tokens_per_s"]) for b, v in tp.items() if "output_tokens_per_s" in v)
        if pts:
            _line(ax, [p[0] for p in pts], [p[1] for p in pts], name)
    _pow2_ticks(ax)
    _style(ax, "Output throughput vs batch size (RAG prompts, 256 output tokens)", "batch size", "output tokens / s")
    _save(fig, ax, out_dir / "throughput_vs_batch.png", made)
    # 2. load test: p95 TTFT vs concurrency, and throughput vs concurrency (two separate charts, one axis each)
    if loads:
        for key, ylabel, title, fname in [
            ("ttft_s_p95", "p95 time to first token (s)", "Tail TTFT under concurrent load", "load_ttft_p95.png"),
            ("output_tokens_per_s", "output tokens / s", "Serving throughput under concurrent load",
             "load_throughput.png")]:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            for name, r in loads.items():
                lv = r["levels"]
                _line(ax, [l["concurrency"] for l in lv], [l[key] for l in lv], name)
            _pow2_ticks(ax)
            _style(ax, title, "concurrent requests", ylabel)
            _save(fig, ax, out_dir / fname, made)
    # 2b. README headline: naive HF server vs vLLM under load, log y so both curves are readable
    if "hf_server" in loads and any(k.startswith("vllm") for k in loads):
        _headline(loads, out_dir, made)
    # 3. context length vs peak memory (HF configs only: torch allocator is exact there)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, r in runs.items():
        if r.get("backend") != "hf":
            continue
        ctx = {k: v for k, v in r.get("context", {}).items() if k.isdigit() and "peak_mem_gb" in v}
        pts = sorted((v["prompt_tokens"], v["peak_mem_gb"]) for v in ctx.values())
        if pts:
            _line(ax, [p[0] for p in pts], [p[1] for p in pts], name)
    _style(ax, "Peak GPU memory vs prompt length (batch 1)", "prompt tokens", "peak allocated GB")
    _save(fig, ax, out_dir / "context_memory.png", made)
    return made


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="reports/phase2")
    args = ap.parse_args(argv)
    d = repo_path(args.dir)
    runs, loads = {}, {}
    for f in sorted(d.glob("*.json")):
        j = json.loads(f.read_text())
        (loads if f.name.startswith("load_") else runs)[f.stem.removeprefix("load_")] = j
    runs = {k: runs[k] for k in ORDER if k in runs} | {k: v for k, v in runs.items() if k not in ORDER}

    L = ["# Phase 2: inference benchmarks\n"]
    if runs:
        any_r = next(iter(runs.values()))
        L.append(f"GPU {any_r.get('gpu')} · model `{any_r.get('model_id')}` · commit `{any_r.get('commit', '?')}` · "
                 f"{any_r['bench_config']['out_tokens']} fixed output tokens, greedy\n")
        L += ["## Load time and memory\n",
              "| config | load s | weights GB | KV cache GB | KV cache capacity (tokens) | GPU used after load (nvidia-smi) |",
              "|---|---|---|---|---|---|"]
        for n, r in runs.items():
            m = r.get("memory", {})
            w = r.get("weights_mem_gb") if r.get("backend") == "hf" else m.get("vllm_weights_gb")
            kv_tok = m.get("vllm_kv_cache_tokens")
            L.append(f"| {n} | {_fmt(r['load_time_s'])} | {_fmt(w)} | {_fmt(m.get('vllm_kv_cache_gb'))} | "
                     f"{f'{kv_tok:,}' if kv_tok else '–'} | {_fmt(r.get('smi_used_gb_after_load'))} |")
        L.append("\nHF weights are torch's allocation after load; HF grows its KV cache per request, so it has no fixed "
                 "capacity. vLLM figures come from its startup log: it reserves `gpu_memory_utilization` of the GPU "
                 "and fills everything beyond the weights with KV cache, which is why nvidia-smi shows ~34 GB for "
                 "every vLLM config.")
        L += ["\n## Single-request latency (batch 1)\n",
              "| config | bucket | prompt tok | TTFT p50 s | ITL p50 ms | latency p50 s | latency p95 s | tok/s |",
              "|---|---|---|---|---|---|---|---|"]
        for n, r in runs.items():
            for b, v in r.get("latency", {}).items():
                L.append(f"| {n} | {b} | {_fmt(v['prompt_tokens_mean'], 0)} | {_fmt(v['ttft_s_p50'], 3)} | "
                         f"{_fmt(v['itl_ms_p50'])} | {_fmt(v['latency_s_p50'])} | {_fmt(v['latency_s_p95'])} | "
                         f"{_fmt(v['tokens_per_s_mean'], 1)} |")
        sizes = sorted({int(b) for r in runs.values() for b in r.get("throughput", {})})
        if sizes:
            L += ["\n## Offline throughput (output tokens/s) vs batch size\n",
                  "| config | " + " | ".join(f"b={s}" for s in sizes) + " |", "|---|" + "---|" * len(sizes)]
            for n, r in runs.items():
                tp = r.get("throughput", {})
                L.append(f"| {n} | " + " | ".join(
                    _fmt(tp.get(str(s), {}).get("output_tokens_per_s"), 0) if "error" not in tp.get(str(s), {})
                    else "OOM" for s in sizes) + " |")
        L += ["\n## Context length (batch 1, 32 output tokens)\n",
              "| config | prompt tok | TTFT s | latency s | KV cache est GB | peak GB |", "|---|---|---|---|---|---|"]
        for n, r in runs.items():
            for k, v in r.get("context", {}).items():
                if k.isdigit() and "prompt_tokens" in v:
                    L.append(f"| {n} | {v['prompt_tokens']} | {_fmt(v['ttft_s'], 3)} | {_fmt(v['latency_s'], 3)} | "
                             f"{_fmt(v['kv_cache_est_gb'], 3)} | "
                             f"{_fmt(v['peak_mem_gb']) if r.get('backend') == 'hf' else '– (pre-allocated)'} |")
    if loads:
        L += ["\n## Concurrent serving (RAG prompts, streaming)\n",
              "| server | concurrency | req/s | out tok/s | TTFT p50 s | TTFT p95 s | ITL p50 ms | latency p95 s |",
              "|---|---|---|---|---|---|---|---|"]
        for n, r in loads.items():
            for l in r["levels"]:
                L.append(f"| {n} | {l['concurrency']} | {_fmt(l['requests_per_s'])} | {_fmt(l['output_tokens_per_s'], 0)} | "
                         f"{_fmt(l['ttft_s_p50'], 3)} | {_fmt(l['ttft_s_p95'], 3)} | {_fmt(l['itl_ms_p50'])} | "
                         f"{_fmt(l['latency_s_p95'])} |")
        for n, r in loads.items():
            m = r.get("memory") or {}
            if m.get("vllm_kv_cache_tokens"):
                L.append(f"\n`{n}` KV cache: {m['vllm_kv_cache_tokens']:,} tokens "
                         f"({_fmt(m.get('vllm_kv_cache_gb'))} GB), weights {_fmt(m.get('vllm_weights_gb'))} GB.")
    made = charts(runs, loads, d)
    if made:
        L.append("\n## Charts\n")
        L += [f"![{m}]({m})" for m in made]
    L.append("\nNotes: vLLM runs use `enable_prefix_caching: false`: the benchmark reuses a fixed prompt set, and "
             "cached prefill would make TTFT and throughput look better than a real workload of new questions. "
             "TTFT for in-process vLLM runs is the latency of a 1-token request (the offline engine "
             "does not stream); the concurrent-serving table has vLLM's streamed TTFT. "
             "vLLM memory is whole-GPU usage from nvidia-smi because vLLM pre-allocates "
             "`gpu_memory_utilization` for its KV cache; HF memory is torch's peak allocation. "
             "hf_server serializes requests (no batching), which is the naive-serving baseline.")
    (d / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
