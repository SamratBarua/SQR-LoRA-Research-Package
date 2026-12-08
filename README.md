# SQR-LoRA research protocol

**Status: experimental protocol / prototype.** This repository does not contain validated performance results. Do not cite the proposed method as outperforming baselines until the experiments have been executed and independently replicated.

## Contents
- `notebooks/SQR_LoRA_experiment.ipynb`: current CUDA pilot notebook.
- `paper/SQR_LoRA_protocol.tex`: IEEE conference-style protocol manuscript.
- `src/allocation.py`: budget-constrained rank-allocation heuristic.
- `tests/test_allocation.py`: CPU tests for budget and rank constraints.
- `requirements.txt`: Python dependencies.
- `AGENTS.md`: instructions for Codex contributors.

## Run the CPU tests
```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Run the GPU pilot

Open [the current benchmark notebook](notebooks/SQR_LoRA_experiment.ipynb) in Google Colab, select a GPU runtime, and run all cells from top to bottom. For a private repository, download the notebook from GitHub and upload it to Colab. The notebook installs its pinned dependencies and downloads the public AG News dataset and Qwen/Qwen2.5-0.5B model from Hugging Face. No personal data or dataset upload is needed.

The pilot uses four-bit NF4, `q_proj` and `v_proj` adapters, four calibration blocks of eight examples, a 256-example training pool with 64 optimizer steps per arm, and 128 held-out test examples. The five arms are fixed rank 4, random allocation, mean sensitivity, and SQR-LoRA with beta 0.5 and 1.0. The notebook checks each arm’s instantiated adapter ranks and exact trainable-parameter count before training.

Run in a fresh runtime or empty working directory. Each completed arm is appended to `results.csv`. At the end, download `experiment_outputs.zip`, which contains `results.csv`, `ranks.csv`, and `environment.json`. Confirm that all five arms are present and report only completed measurements. If a later arm fails, keep the available CSVs and the exact error.

## Run with Claude Code

Connect Claude Code to this repository and give it this task:

> Use the current default branch and run `notebooks/SQR_LoRA_experiment.ipynb`. Check for a CUDA GPU before starting. If there is no CUDA GPU, stop before training and tell me to run this notebook in a GPU-enabled Colab session. Allow downloads of the pinned Python packages and the public model and dataset. Preserve the experiment protocol, document any execution fixes, and verify all five matched-budget arms. Return the outputs ZIP and any logs. Never replace the GPU pilot with synthetic or CPU results.

## Research safeguards
1. Record the exact model and dataset revisions, package versions, GPU, seeds, and all failed runs.
2. Use a validation split to choose hyperparameters; do not tune on the test set.
3. Repeat across independent training seeds and calibration draws.
4. Report calibration overhead and matched trainable-parameter budgets.
5. Do not fabricate results. The notebook is a pilot, not a confirmatory study.
6. Verify author names, affiliations, contributions, licenses, references, and disclosure requirements before public release.

## Proposed method caveat
The current pilot uses cross-subset variability of adapter-gradient sensitivity as a heuristic stability penalty. It does **not** directly estimate weight reconstruction error or provide a statistical confidence bound. Novelty versus recent adaptive-rank and quantization-aware methods remains to be established through a systematic literature review.

## Authors
Akash Barua (first author); Samrat Barua (confirmed corresponding author, samratsamofficial@gmail.com). Author affiliations and final contributions should be reviewed before submission.
