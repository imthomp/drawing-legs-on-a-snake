# Human evaluation — how to run (mteval deployment)

Systems (NLLB-3.3B, held-out sentences containing a character NLLB maps to <unk>):
  lora_new_embeddings = LoRA + trained embeddings for unknown characters
  lora_only           = LoRA on the same mined data, unknown characters left as <unk>

## Batches to upload (eval type: **rank**)
1. `mteval_english_reference.tsv` — 200 items, primary. English speakers. The box shows the **reference
   translation**; evaluators compare each system translation to it.
2. `mteval_chinese_check.tsv` — 50-item subset of the same items, source-aware check. Chinese speaker(s).
   The box shows the Chinese source with characters NLLB cannot read marked 【like this】, then ‖ Reference: ….

Instructions to give (lab protocol): give the better translation 1 and the other 2; equal → same number.
The `[#n]` prefix is an item id — evaluators can ignore it. 13 of the 200 pairs are identical (should get 1/1).

## Collecting results
Download each evaluator's results (`/results?key=...`) and save as `human_eval/raw/<evaluator>.tsv`
(one file per evaluator; names must be unique), keeping English and Chinese runs in separate folders.

## Scoring
    PYTHONPATH=src .venv/bin/python src/make_human_eval.py --tag _english --score human_eval/raw/english/*.tsv
    PYTHONPATH=src .venv/bin/python src/make_human_eval.py --tag _chinese --score human_eval/raw/chinese/*.tsv
→ human_eval/results_english.json / results_chinese.json: rank metric, wins, ties (mean + per evaluator),
  sign test per evaluator, Fleiss' κ (3 categories), Krippendorff's α (ordinal, [0,1,2]),
  Unanimous / Soft / Hard-with-tie / Hard counts.

`key.csv` maps item ids to source indices (do not share with evaluators; the TSVs carry no system labels
visible in the app — mteval shuffles order and hides headers).
