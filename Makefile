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

# Phase 2: inference benchmarks (see README "Phase 2")
.PHONY: bench-prompts bench-hf bench-vllm load-test bench-report bench-quality
bench-prompts:
	python -m mindguide.bench.prompts
bench-hf:
	bash hpc/submit.sh hpc/slurm/bench_hf.sbatch
bench-vllm:
	bash hpc/submit.sh hpc/slurm/bench_vllm.sbatch
load-test:
	bash hpc/submit.sh hpc/slurm/load_test.sbatch
bench-quality:
	bash hpc/submit.sh hpc/slurm/bench_quality.sbatch
bench-report:
	python -m mindguide.bench.report
