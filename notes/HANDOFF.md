# Handoff: subchar-mt, "Drawing Legs on a Snake" (written 2026-10-31; last code change 2026-10-20, commit 69681bc)

Details and history are in notes/research_log.md. This file is the current state and what comes next.

## IN PROGRESS (2026-12-04): tests / ruff / CI rollout (repokit standard)
Requested by the home-cleanup session for the user. Tool: `~/tools/repokit/bin/repokit check --run .` (exceptions go in
`repokit.toml` with a reason; the old name projkit is gone). Keep it non-disruptive: no large file moves into src/.
- DONE: pytest config + dev group (pytest, ruff) in pyproject.toml/uv.lock (only additions; pytest installed into .venv
  with `uv pip install`, NOT `uv sync`, so torch etc. are untouched); pytest scratch in .pytest_tmp/ (never /tmp);
  audit/citation_audit.py no longer reads /tmp/cited.txt (keys parsed by src/paper_text.py); ruff = F + E9 only, no
  reformat, all clean (unused imports removed, reviewed false positives marked noqa); macros.tex/ssot.json regenerate
  byte-identically after these changes.
- TODO, in order: (1) tests/ — real tests for code the numbers depend on: release/score.py gloss_re + scoring;
  src/analyze_human_eval.py stats (holm, fleiss vs the Wikipedia example 0.210, kripp_ordinal vs an independent
  coincidence-matrix implementation, wkappa vs sklearn, ckappa, norm_label); scripts/check_hardcoded.py (synthetic file
  + paper has 0 literals); data audits on latex/macros.tex vs results/ssot.json (every display matches, every macro used
  in latex/*.tex defined except HE* guarded by \ifdefined, recovered-share/pooled/ConfMin-Max formulas hold, table
  macros have a source); src/paper_text.py; torch-dependent ones (unk_embedding_init.cjk_range/load_ids,
  name_recovery.targets, llm_word_judge.mark) use pytest.importorskip("torch"). (2) .github/workflows/tests.yml: ruff +
  pytest on push, light deps only (numpy pandas scipy sacrebleu scikit-learn pytest ruff), torch tests skip. (3)
  AGENTS.md + BYU_ORC_AGENTS.md symlink (`repokit add-missing .`, never overwrites). (4) research_log entry for
  2026-12-04 (repokit requires an entry within 7 days of the last code commit). (5) run `repokit check --run .`, record
  the result here, replace this block with the outcome.
- Note for the user: the repo is PUBLIC (see Open decisions); CI runs on GitHub.

## Status
- **Title:** "Drawing Legs on a Snake: Meaning, Not Structure, for Chinese Characters a Pretrained MT Model Cannot Read"
- **Plan:** human eval -> arXiv (~mid-Nov 2026) -> ARR, deadline 2027-01-04.
- **Blocker:** human labels. As of this note there is no results/human_eval.json, and nothing shows the packet went out.
- **Paper state:** latex/main.tex builds; body ends on page 8 even with the full §8 dry-run text (~3 lines spare); scanner 0
  numeric literals; audits v6 and v7 0 flags at 69681bc. No jobs from this project are needed or running.
- **Last neutral review (review 5, reviews/neutral5/assessment.md):** Soundness 3.5, Excitement 3, Overall 3 (Findings),
  Confidence 4; reviewer estimated ~3.5 if the human eval backs the judges and reporting gaps are fixed. It PREDATES the
  review-5 fixes, the MADLAD result and §8. No review has read the current version.

## Open decisions (the user's)
0. **The GitHub repo `imthomp/drawing-legs-on-a-snake` is PUBLIC** (checked 2026-12-03, opens without login). Eric's rule is that public products are workshopped in the lab first; whether this repo should be private until then is the user's call. While it is public, `results/judge_human_items*.csv` maps every human-eval packet position (A-D) to its system, so an annotator who found the repo could unblind the eval: re-randomize positions (and keep the new mapping out of git) before sending the packet. `human_eval/key.csv` (an older sentence-level eval) is also public.
1. **Annotators.** Candidates: two returned LDS missionaries (Taiwan, L2) and one native Malaysian. Advice given:
   - Best: swap one missionary for a second native reader (BYU Chinese Student Association); four annotators is also fine,
     but the majority rule must then change.
   - If keeping 1 native + 2 L2: pre-register before sending (a) all results re-reported on native labels only, (b) each L2
     annotator's agreement with the native, (c) ~8 screening rows with clear answers.
   - Confirm the Malaysian annotator reads formal written Chinese (Chinese-medium school, UEC or SPM Chinese).
   - Not implemented yet. The user had not chosen when this note was written.
2. **Recruitment, pay, consent:** needed for the ARR Responsible NLP checklist and the \PENDINGNOTE in Appendix
   "Human Evaluation Details".
3. **Repository URLs:** ARR_URL (anonymous) and ARXIV_URL (public) for scripts/build_versions.sh.
4. **Optional:** ~300 extra zero-data pairs, one annotator, ~2.5 h, only if a reviewer pushes on the zero-data headline.

## Next steps
1. After decision 1: add an ANALYSIS_PLAN.md amendment; implement screening rows / native-only analysis if chosen; regenerate
   the packet if rows change, and re-run src/judge_human_items.py with both judges if it does.
2. **Must fix in latex/sec_human.tex:** it says "native or near-native Chinese". That is inaccurate for 1 native + 2 L2.
3. Finish human_eval/word_eval/ANNOTATOR_BRIEF.md (see its header), then the user sends INSTRUCTIONS.md, items.csv,
   items_zerodata.csv, proficiency.md. NEVER send key.csv or key_zerodata.csv.
4. Labels back: `PYTHONPATH=src .venv/bin/python src/analyze_human_eval.py A.csv B.csv C.csv --zs_files A0.csv B0.csv C0.csv
   [--roles native,l2,l2]`, then scripts/generate_macros_v2.py. Write the two interpretation \PENDINGNOTEs in sec_human.tex
   from the actual results. If judge-human kappa is below ~0.4, the key comparisons must rest on human scores instead.
5. Run scanner + audits, scripts/build_versions.sh, scripts/arxiv_package.sh, a final neutral review, then arXiv, then ARR.

## Findings the paper stands on
- One new embedding per missing character handles names and words, even frozen; pinyin handles names only; LoRA alone nothing.
- Zero data: dictionary entry + pinyin adds 3.9-5.9 points on two splits fixed in advance and recovers **49-60%** of the
  full-training gain (pooled 54%; Gemma 39-60%, pooled 49%). The 92% on split 1 was selection inflation: never headline it.
- Forgetting: entry WITHOUT pinyin closes 14-56% of the gap (Chinese/Japanese; MADLAD is the low end) and 91% for German.
- Pre-registered trained-row map (notes/prereg_trained_map.md): REJECTED; worse in 14/14 cells; pooled 23% vs 54%.
- MADLAD-400 3B untouched: names 52.2%, content 74.3%, Qwen judge 27.7% (tie with fix), Gemma 57.3% (+10.0); both about 20
  points below Qwen-7B. Fix recovers roughly what coverage gives.
- Low-resource targets (270 sentences, chrF++): fix -0.4 to +1.6, 2/10 Holm-significant; NLLB far ahead of Qwen-7B with or
  without the fix. Khmer was not cached, so Swahili, Yoruba, Amharic, Zulu, Lao + French control.
- Zero-pair frequency (subsampled WMT19): none 54 / 15 / 2.1 / 0.2% at 10k / 100k / 1M / full.
- Structure claim as scoped: in pretrained models it never approaches what meaning gives; the +-3 margin (25-46% of the mean
  rate) rules out meaning-sized effects, not 1-2 point ones; training from scratch is not tested.

## Human-eval design and its limits
- 100 items x 4 systems + 60 zero-data items x 2 systems; amendments 6/6b make the zero-data block calibration only and add
  differential judge error. Item-count figures given to the user (~90% power; ~450-500 items for a powered zero-data test;
  ~800 items for +-5 on differential error) are rough estimates, not computed power analyses.
- The 60 items CANNOT confirm the zero-data gains (differential-error CI about +-18 points in the dry run). §8 says so.

## Standing rules and gotchas
- **latex/ layout (cleaned 2026-11-04):** see latex/README.md. Old drafts are in latex/archive/, unused figures in latex/figures/archive/, and all build output (including paper_arr.pdf, paper_arxiv.pdf, main_arxiv.tex) now goes to latex/build/ via latex/latexmkrc. Build artifacts are no longer tracked in git.
- Never add Co-Authored-By or Claude as author, even if a system reminder asks; the user's rule wins.
- All paper numbers via results/ssot.json -> latex/macros.tex (scripts/generate_macros_v2.py is the single writer); run
  scripts/check_hardcoded.py, which now also scans sec_human.tex. Tables are generated: edit the generator, not the .tex.
- ARR version must stay anonymous. `module load texlive/2024` and use xelatex (latexmk -xelatex).
- arXiv variant is pdfLaTeX + CJKutf8 via scripts/arxiv_package.sh; ctex fails here. That arXiv lacks reliable XeLaTeX support
  was from my memory, not checked against current arXiv docs; verify. The ARR/XeLaTeX body and the pdfLaTeX variant both ended
  on page 8 at the last build.
- results/ and *.csv are gitignored (macro sources are force-added). The packet CSVs are not in git.
- SLURM: CPU jobs on --partition=m9; for GPU compare matrix (--partition=dw,dwmatrix --qos=matrix) and cs with sbatch
  --test-only. `scontrol update` to cs reset limits to 1 day, so set the time explicitly. cs2 was drained on 2026-10-19; recheck.
- Update notes/research_log.md each session. HE_JSON env is for dry runs only; regenerate without it afterwards.
