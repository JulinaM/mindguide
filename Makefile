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
bench-smoke:
	CONFIGS="hf_bf16 hf_4bit" BENCH_ARGS=--quick bash hpc/submit.sh hpc/slurm/bench_hf.sbatch --time=00:45:00 --job-name=mg-smoke-hf
	CONFIGS="vllm_bf16 vllm_awq" BENCH_ARGS=--quick bash hpc/submit.sh hpc/slurm/bench_vllm.sbatch --time=00:45:00 --job-name=mg-smoke-vllm
	BENCH_ARGS=--quick bash hpc/submit.sh hpc/slurm/load_test.sbatch --time=00:45:00 --job-name=mg-smoke-load
bench-hf:
	for c in $(HF_CONFIGS); do CONFIGS=$$c PARTITION=$(LONG_PARTITION) bash hpc/submit.sh hpc/slurm/bench_hf.sbatch --job-name=mg-bench-$$c; done
bench-vllm:
	for c in $(VLLM_CONFIGS); do CONFIGS=$$c PARTITION=$(LONG_PARTITION) bash hpc/submit.sh hpc/slurm/bench_vllm.sbatch --job-name=mg-bench-$$c; done
load-test:
	PARTITION=$(LONG_PARTITION) bash hpc/submit.sh hpc/slurm/load_test.sbatch
bench-quality:
	PARTITION=$(LONG_PARTITION) bash hpc/submit.sh hpc/slurm/bench_quality.sbatch
bench-report:
	python -m mindguide.bench.report
