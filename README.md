# SQR-LoRA research protocol

**Status: experimental protocol / prototype.** This repository does not contain validated performance results. Do not cite the proposed method as outperforming baselines until the experiments have been executed and independently replicated.

## Contents
- `notebooks/SQR_LoRA_experiment.ipynb`: Colab-oriented pilot notebook.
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
Open `notebooks/SQR_LoRA_experiment.ipynb` in Google Colab, select a GPU runtime, and run the notebook from top to bottom. The first run downloads the model and dataset. Free GPU availability and memory are not guaranteed.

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
