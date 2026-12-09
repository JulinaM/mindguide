# Phase 2: inference benchmarks

GPU NVIDIA A100-PCIE-40GB · model `Qwen/Qwen2.5-3B-Instruct` · commit `1397cc4` · 256 fixed output tokens, greedy

## Load time and memory

| config | load s | weights GB | KV cache GB | KV cache capacity (tokens) | GPU used after load (nvidia-smi) |
|---|---|---|---|---|---|
| hf_bf16 | 8.37 | 6.17 | – | – | 6.24 |
| hf_8bit | 13.35 | 3.48 | – | – | 3.73 |
| hf_4bit | 11.12 | 2.11 | – | – | 2.47 |
| vllm_bf16 | 65.96 | 6.21 | 28.92 | 765,952 | 33.82 |
| vllm_gptq_int8 | 79.39 | 3.52 | 31.63 | 837,632 | 33.83 |
| vllm_awq | 70.09 | 2.08 | 33.06 | 876,544 | 33.83 |

HF weights are torch's allocation after load; HF grows its KV cache per request, so it has no fixed capacity. vLLM figures come from its startup log: it reserves `gpu_memory_utilization` of the GPU and fills everything beyond the weights with KV cache, which is why nvidia-smi shows ~34 GB for every vLLM config.

## Single-request latency (batch 1)

| config | bucket | prompt tok | TTFT p50 s | ITL p50 ms | latency p50 s | latency p95 s | tok/s |
|---|---|---|---|---|---|---|---|
| hf_bf16 | short | 144 | 0.035 | 31.60 | 8.10 | 8.11 | 31.6 |
| hf_bf16 | rag | 1133 | 0.051 | 31.80 | 8.16 | 8.18 | 31.4 |
| hf_bf16 | long | 2720 | 0.116 | 31.70 | 8.20 | 8.23 | 31.2 |
| hf_8bit | short | 144 | 0.178 | 145.30 | 37.23 | 37.43 | 6.9 |
| hf_8bit | rag | 1133 | 0.219 | 143.50 | 36.80 | 37.25 | 7.0 |
| hf_8bit | long | 2720 | 0.311 | 142.20 | 36.59 | 36.70 | 7.0 |
| hf_4bit | short | 144 | 0.064 | 42.80 | 10.98 | 11.00 | 23.3 |
| hf_4bit | rag | 1133 | 0.093 | 43.00 | 11.07 | 11.09 | 23.1 |
| hf_4bit | long | 2720 | 0.176 | 42.60 | 11.04 | 11.10 | 23.2 |
| vllm_bf16 | short | 144 | 0.013 | 7.20 | 1.85 | 1.85 | 138.5 |
| vllm_bf16 | rag | 1133 | 0.044 | 7.30 | 1.91 | 1.92 | 134.2 |
| vllm_bf16 | long | 2720 | 0.109 | 7.30 | 1.98 | 2.01 | 129.3 |
| vllm_gptq_int8 | short | 144 | 0.015 | 5.10 | 1.31 | 1.31 | 195.7 |
| vllm_gptq_int8 | rag | 1133 | 0.053 | 5.10 | 1.36 | 1.39 | 187.4 |
| vllm_gptq_int8 | long | 2720 | 0.133 | 5.20 | 1.45 | 1.49 | 176.3 |
| vllm_awq | short | 144 | 0.014 | 4.30 | 1.11 | 1.11 | 231.2 |
| vllm_awq | rag | 1133 | 0.051 | 4.30 | 1.16 | 1.18 | 220.8 |
| vllm_awq | long | 2720 | 0.125 | 4.40 | 1.24 | 1.28 | 206.1 |

## Offline throughput (output tokens/s) vs batch size

| config | b=1 | b=2 | b=4 | b=8 | b=16 | b=32 | b=64 |
|---|---|---|---|---|---|---|---|
| hf_bf16 | 34 | 61 | 117 | 230 | 380 | 463 | 518 |
| hf_8bit | 7 | 13 | 26 | 50 | 92 | 157 | 247 |
| hf_4bit | 25 | 45 | 89 | 163 | 312 | 432 | 494 |
| vllm_bf16 | 135 | 277 | 525 | 961 | 1601 | 2386 | 3253 |
| vllm_gptq_int8 | 190 | 366 | 675 | 1182 | 1779 | 2367 | 2846 |
| vllm_awq | 224 | 432 | 786 | 1376 | 2049 | 2631 | 3059 |

## Context length (batch 1, 32 output tokens)

| config | prompt tok | TTFT s | latency s | KV cache est GB | peak GB |
|---|---|---|---|---|---|
| hf_bf16 | 285 | 0.034 | 1.015 | 0.012 | 6.22 |
| hf_bf16 | 541 | 0.033 | 1.014 | 0.021 | 6.25 |
| hf_bf16 | 1053 | 0.050 | 1.025 | 0.040 | 6.32 |
| hf_bf16 | 2077 | 0.092 | 1.075 | 0.078 | 6.44 |
| hf_bf16 | 4125 | 0.184 | 1.167 | 0.153 | 6.68 |
| hf_bf16 | 7709 | 0.359 | 1.338 | 0.285 | 7.11 |
| hf_8bit | 285 | 0.169 | 4.487 | 0.012 | 3.50 |
| hf_8bit | 541 | 0.174 | 4.513 | 0.021 | 3.54 |
| hf_8bit | 1053 | 0.188 | 4.517 | 0.040 | 3.62 |
| hf_8bit | 2077 | 0.226 | 4.545 | 0.078 | 3.78 |
| hf_8bit | 4125 | 0.350 | 4.694 | 0.153 | 4.11 |
| hf_8bit | 7709 | 0.624 | 4.908 | 0.285 | 4.71 |
| hf_4bit | 285 | 0.063 | 1.375 | 0.012 | 2.16 |
| hf_4bit | 541 | 0.063 | 1.373 | 0.021 | 2.19 |
| hf_4bit | 1053 | 0.063 | 1.381 | 0.040 | 2.23 |
| hf_4bit | 2077 | 0.101 | 1.418 | 0.078 | 2.34 |
| hf_4bit | 4125 | 0.194 | 1.510 | 0.153 | 2.58 |
| hf_4bit | 7709 | 0.368 | 1.685 | 0.285 | 3.01 |
| vllm_bf16 | 285 | 0.017 | 0.243 | 0.012 | – (pre-allocated) |
| vllm_bf16 | 541 | 0.026 | 0.255 | 0.021 | – (pre-allocated) |
| vllm_bf16 | 1053 | 0.041 | 0.273 | 0.040 | – (pre-allocated) |
| vllm_bf16 | 2077 | 0.078 | 0.313 | 0.078 | – (pre-allocated) |
| vllm_bf16 | 4125 | 0.165 | 0.397 | 0.153 | – (pre-allocated) |
| vllm_bf16 | 7709 | 0.322 | 0.561 | 0.285 | – (pre-allocated) |
| vllm_gptq_int8 | 285 | 0.020 | 0.180 | 0.012 | – (pre-allocated) |
| vllm_gptq_int8 | 541 | 0.030 | 0.194 | 0.021 | – (pre-allocated) |
| vllm_gptq_int8 | 1053 | 0.052 | 0.221 | 0.040 | – (pre-allocated) |
| vllm_gptq_int8 | 2077 | 0.101 | 0.269 | 0.078 | – (pre-allocated) |
| vllm_gptq_int8 | 4125 | 0.208 | 0.379 | 0.153 | – (pre-allocated) |
| vllm_gptq_int8 | 7709 | 0.414 | 0.591 | 0.285 | – (pre-allocated) |
| vllm_awq | 285 | 0.019 | 0.153 | 0.012 | – (pre-allocated) |
| vllm_awq | 541 | 0.029 | 0.167 | 0.021 | – (pre-allocated) |
| vllm_awq | 1053 | 0.050 | 0.193 | 0.040 | – (pre-allocated) |
| vllm_awq | 2077 | 0.096 | 0.239 | 0.078 | – (pre-allocated) |
| vllm_awq | 4125 | 0.195 | 0.340 | 0.153 | – (pre-allocated) |
| vllm_awq | 7709 | 0.389 | 0.537 | 0.285 | – (pre-allocated) |

## Concurrent serving (RAG prompts, streaming)

| server | concurrency | req/s | out tok/s | TTFT p50 s | TTFT p95 s | ITL p50 ms | latency p95 s |
|---|---|---|---|---|---|---|---|
| hf_server | 1 | 0.12 | 32 | 0.097 | 0.141 | 31.00 | 8.04 |
| hf_server | 2 | 0.13 | 32 | 8.049 | 8.098 | 30.80 | 15.93 |
| hf_server | 4 | 0.13 | 32 | 23.854 | 23.930 | 30.70 | 31.76 |
| hf_server | 8 | 0.13 | 32 | 55.599 | 55.717 | 30.70 | 63.57 |
| hf_server | 16 | 0.13 | 32 | 118.967 | 119.118 | 30.70 | 126.94 |
| vllm_bf16 | 1 | 0.53 | 136 | 0.045 | 0.059 | 7.20 | 1.90 |
| vllm_bf16 | 2 | 1.08 | 277 | 0.065 | 0.107 | 7.00 | 1.88 |
| vllm_bf16 | 4 | 2.05 | 524 | 0.135 | 0.185 | 7.10 | 1.99 |
| vllm_bf16 | 8 | 3.74 | 956 | 0.183 | 0.306 | 7.60 | 2.21 |
| vllm_bf16 | 16 | 6.26 | 1603 | 0.284 | 0.554 | 8.90 | 2.83 |
| vllm_bf16 | 32 | 9.33 | 2389 | 0.379 | 1.177 | 11.80 | 4.20 |
| vllm_bf16 | 64 | 11.89 | 3045 | 1.381 | 2.726 | 15.10 | 5.36 |

`vllm_bf16` KV cache: 772,096 tokens (29.25 GB), weights 6.21 GB.

## Charts

![throughput_vs_batch.png](throughput_vs_batch.png)
![load_ttft_p95.png](load_ttft_p95.png)
![load_throughput.png](load_throughput.png)
![headline_serving.png](headline_serving.png)
![context_memory.png](context_memory.png)

Notes: vLLM runs use `enable_prefix_caching: false`: the benchmark reuses a fixed prompt set, and cached prefill would make TTFT and throughput look better than a real workload of new questions. TTFT for in-process vLLM runs is the latency of a 1-token request (the offline engine does not stream); the concurrent-serving table has vLLM's streamed TTFT. vLLM memory is whole-GPU usage from nvidia-smi because vLLM pre-allocates `gpu_memory_utilization` for its KV cache; HF memory is torch's peak allocation. hf_server serializes requests (no batching), which is the naive-serving baseline.
