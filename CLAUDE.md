# MindGuide: notes for Claude

Source-grounded mental health information assistant (Qwen2.5-3B-Instruct + RAG + safety guards), built as an
MLE portfolio project. Read `STATUS.md` first for where the project is and what's next.

## How work happens here
- Code is written in cloud sessions with **no GPU and no access to the health websites**. Everything that needs
  a GPU or the internet sources runs on the owner's university cluster via SLURM, and results come back as pasted
  `reports/**/summary.md` or committed report files.
- One thread per phase. Update `STATUS.md` at the end of each phase or when a key result lands.
- Ask before creating repos or pushing anything outside `main`/feature branches of this repo.

## Cluster (OSC Ascend)
- GPU: NVIDIA A100-PCIE-40GB (39.5 GB usable), compute capability 8.0, bf16 OK. torch 2.14.1+cu130.
- SLURM: account `pgs0218` or `pgs0413` (required), partitions `debug-nextgen` (1 h) and `nextgen` (7 d),
  `--gres=gpu:1`. Default `batch` and `gpu` partitions are inactive/draining. Settings live in `hpc/cluster.env`
  (gitignored); `hpc/submit.sh` applies them.
- Env: venv at `$MG_WORKDIR/venv` (default `$HOME/mindguide_work`), HF cache under it. On the login node run
  `source hpc/activate.sh` before any `python -m mindguide...` command. Compute nodes have internet.
- vLLM lives in a separate venv, `$MG_WORKDIR/venv-vllm` (`bash hpc/setup_vllm_env.sh`; vLLM pins its own torch and
  needs Python >= 3.11: built from the `python/3.12` module via `MG_PYTHON`). SLURM jobs select it with
  `MG_VENV_NAME=venv-vllm`. Don't `module load python` before using the main env: it shadows the venv's python.
- Storage limits: home and project space (`/fs/ess/PGS0413`) cap the number of files (project: 100,000), and a vLLM
  venv alone has well over 100k files. So `venv-vllm` is a symlink to `/fs/scratch/PGS0413/$USER/venv-vllm` (scratch
  purges files left unused for a while; rerun the setup script if it disappears). `hf_cache` is a symlink to
  `/fs/ess/PGS0413/$USER/hf_cache`. Install with `PIP_NO_CACHE_DIR=1`.
- vLLM must run with `VLLM_USE_FLASHINFER_SAMPLER=0` (set by `hpc/common.sh` for the vLLM env): FlashInfer's sampler
  JIT picks up the cluster's older nvcc and fails with `Unknown option '--compress-mode=size'`.
- Jobs longer than 1 h must go to `nextgen`: Phase 2 Make targets pass `PARTITION=nextgen` (`LONG_PARTITION`).
  sbatch options must come before the script path (`bash hpc/submit.sh --time=... script.sbatch`); options after
  it are passed to the script and silently ignored by SLURM.

## Commands
- Tests (CPU, no model): `python -m pytest -q`. All tests must pass before pushing.
- Cluster: `make smoke | index | eval | api` (see README).
- Phase 2: `make bench-prompts | bench-smoke | bench-hf | bench-vllm | load-test | bench-quality | bench-report`;
  `--quick` results go to `reports/phase2/smoke/`, full results to `reports/phase2/`.
- Re-score saved eval responses without the GPU: `python -m mindguide.eval.rescore --dir reports/phase1`.

## Conventions
- Never commit model weights, datasets, scraped corpora or FAISS indexes (`data/raw`, `data/processed` are ignored).
  `data/eval/*.jsonl` and `reports/` ARE committed.
- Every reported number must name the commit and config that produced it (the eval/bench scripts record this).
- Don't claim improvements without a measured before/after on the same eval set.
- Benchmarks reuse a fixed prompt set, so vLLM runs keep prefix caching OFF (`enable_prefix_caching: false`,
  `--disable-prefix-caching`); otherwise cached prefill inflates TTFT/throughput. Sanity-check TTFT against the
  compute floor: prefill needs ~2 x 3.1e9 x prompt_tokens FLOPs, at most 312 TFLOPS on the A100 (~22 ms per 1.1k tokens).
- Behavior scoring in `src/mindguide/eval/metrics.py` is regex-based and has misread correct answers twice.
  When a score moves unexpectedly, read the actual responses before changing model-side code; add any missed
  phrasing as a test case. Scorer changes tuned on eval_v1 make eval_v1 scores optimistic; use held-out items.
- Safety: crisis messages are routed by `safety/crisis.py` before the LLM; diagnosis/medication requests get
  an extra instruction from `safety/scope.py`. Eval crisis items are synthetic only; never add real disclosures.
- Sources: NIMH, MedlinePlus health topics (no `/ency/` A.D.A.M. pages), SAMHSA, 988 Lifeline. Fix moved URLs in
  `configs/sources.yaml` and run `python -m mindguide.rag.ingest --check` on the cluster.
