# Superseded experiment code

These modules are retained to preserve the history and reproducibility of
experiments that no longer feed the current paper.

- `generate_macros_v1.py` generated an earlier paper's SSOT and macros.  The
  only current writer is `scripts/generate_macros_v2.py`.
- `finetune_experiment_v3.py` and `finetune_experiment_v4.py` were replaced by
  the corrected v8 grid (`src/finetune_experiment_v8.py`).
- The v5--v7 experiment drivers and v4--v6 aggregators produce result families
  that are not read by the current macro generator or independent audits.

The corresponding historical SLURM launchers remain in `scripts/` and point
here, so an old run can still be reproduced deliberately.  Do not use these
modules as the starting point for new experiments.
