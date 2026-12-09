# Local (no GPU) targets
.PHONY: test lint check-sources
test:
	python -m pytest -q
check-sources:
	python -m mindguide.rag.ingest --check

# Cluster targets: submit SLURM jobs (see hpc/README section in README.md)
.PHONY: smoke index eval api
smoke:
	bash hpc/submit.sh hpc/slurm/smoke_test.sbatch
index:
	bash hpc/submit.sh hpc/slurm/build_index.sbatch
eval:
	bash hpc/submit.sh hpc/slurm/run_eval.sbatch
api:
	bash hpc/submit.sh hpc/slurm/serve_api.sbatch

# Phase 2: inference benchmarks (see README "Phase 2"). Full runs go to the long partition, one job per
# config so they run in parallel; smoke runs fit the 1-hour debug partition.
LONG_PARTITION ?= nextgen
HF_CONFIGS ?= hf_bf16 hf_8bit hf_4bit
VLLM_CONFIGS ?= vllm_bf16 vllm_gptq_int8 vllm_awq
.PHONY: bench-prompts bench-smoke bench-hf bench-vllm load-test bench-quality bench-report
bench-prompts:
	python -m mindguide.bench.prompts
# sbatch options (--time, --job-name) must come BEFORE the script path; anything after it goes to the script.
# Make runs each recipe line in its own shell, so env vars are set per command.
bench-smoke:
	PARTITION=debug-nextgen BENCH_ARGS=--quick CONFIGS="hf_bf16 hf_4bit" bash hpc/submit.sh --time=00:45:00 --job-name=mg-smoke-hf hpc/slurm/bench_hf.sbatch
	PARTITION=debug-nextgen BENCH_ARGS=--quick CONFIGS="vllm_bf16 vllm_awq" bash hpc/submit.sh --time=00:45:00 --job-name=mg-smoke-vllm hpc/slurm/bench_vllm.sbatch
	PARTITION=debug-nextgen BENCH_ARGS=--quick bash hpc/submit.sh --time=00:45:00 --job-name=mg-smoke-load hpc/slurm/load_test.sbatch
bench-hf:
	for c in $(HF_CONFIGS); do CONFIGS=$$c PARTITION=$(LONG_PARTITION) bash hpc/submit.sh --job-name=mg-bench-$$c hpc/slurm/bench_hf.sbatch; done
bench-vllm:
	for c in $(VLLM_CONFIGS); do CONFIGS=$$c PARTITION=$(LONG_PARTITION) bash hpc/submit.sh --job-name=mg-bench-$$c hpc/slurm/bench_vllm.sbatch; done
load-test:
	PARTITION=$(LONG_PARTITION) bash hpc/submit.sh hpc/slurm/load_test.sbatch
bench-quality:
	PARTITION=$(LONG_PARTITION) bash hpc/submit.sh hpc/slurm/bench_quality.sbatch
bench-report:
	python -m mindguide.bench.report
