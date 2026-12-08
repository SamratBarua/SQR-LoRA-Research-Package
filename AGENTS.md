# Codex guidance — SQR-LoRA

Research status: PROTOCOL / PILOT ONLY. Never manufacture experimental measurements, citations, charts, or evidence of model superiority. Never publish or change repository visibility without explicit authorization.

## Expected workflow
- First run `python -m pytest -q`.
- Make focused changes with tests and document assumptions and failures.
- Review `src/allocation.py` against the notebook's method.
- Verify PEFT rank_pattern name matching, layerwise parameter counts, data splits, causal label masking, GPU memory measurements, and treatment of calibration overhead before relying on results.
- Pin and report package and model revisions; capture random seeds.
- Baselines must use matched parameter budgets and equivalent compute where practical.
- Select beta and other hyperparameters only using validation, never the held-out test set.
- Keep original author order and affiliations provisional until the authors verify them.
- Do not represent a proposed method as an established discovery or peer-reviewed work.
- GPU training should be run in an appropriate GPU-enabled environment such as Google Colab; do not assume Codex or GitHub Actions supply a GPU.
