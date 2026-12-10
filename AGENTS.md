# Instructions for coding agents

- Start with `notes/HANDOFF.md` (current state, open decisions); history is in `notes/research_log.md`. Add a dated
  `## YYYY-MM-DD` research-log entry every working session and keep the handoff current.
- Name every Slurm job `DL_<desc>` (e.g. `DL_teacher`, `DL_judge_s1_nllb-3.3B`).
- Follow `BYU_ORC_AGENTS.md` (cluster rules). Never use /tmp; scratch goes under ~/nobackup/... and is deleted when done.
- Layout (legacy, kept as is until after submission): experiment and analysis code in `src/` (flat modules, imported
  with `PYTHONPATH=src`), entry points and the macro generator in `scripts/`, independent audits in `audit/`, the paper
  in `latex/` (see `latex/README.md`), tests in `tests/`.
- Paper numbers: `scripts/generate_macros_v2.py` is the single writer of `results/ssot.json` and `latex/generated/macros.tex` (and every `latex/generated/table_*.tex`);
  tables are generated too. Never hand-type a number; `scripts/check_hardcoded.py` must report 0 literals.
- Before committing: `.venv/bin/python -m pytest` (torch-dependent tests run only locally; CI skips them) and
  `uvx ruff check .` (pyflakes + syntax rules only; do not mass-reformat). Every bug fix gets a regression test.
- Before ending a session: `~/tools/repokit/bin/repokit check --run .` and drive errors to zero (justified exceptions
  go in `repokit.toml` with a reason).
- The GitHub repo is public. Do not post, release, or make anything newly public without the user confirming the lab
  has workshopped it. The human-eval packet keys (`human_eval/word_eval/key*.csv`) must never be committed.
- Commit and push; no AI attribution in commits, and Claude is never an author or contributor.
