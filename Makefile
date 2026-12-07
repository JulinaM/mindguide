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
