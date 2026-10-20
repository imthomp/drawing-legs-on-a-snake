# Pre-registration: dictionary map fit on trained new rows (2026-10-20, committed before any result exists)

**Hypothesis.** The pre-specified prior (encoder-read full CC-CEDICT entry + pinyin, 2:1; `gm_full_ctx_py`) maps into the
space of the known characters' *pretrained* embeddings, but a held-out row must work alongside the ~5.5k *newly trained*
rows of the zero-data fix, which drift to a shared region (Appendix: initialization fidelity). Fitting the same map on the
trained new rows should place the prior where trained rows live and recover more of the full-training gain.

**Single variant (`tr_full_ctx_py`), no other variants will be tried or reported as alternatives:**
- features: identical to `gm_full_ctx` (mean encoder states of the full entry, src_lang eng_Latn);
- targets: the trained rows of the zero-data run (`results/unk_v3_zs<sfx>/<m>/mean_cjk_newrows.pt`), i.e. rows that moved
  from the mean initialization (L2 > 1e-3), excluding held-out characters, with a CC-CEDICT entry;
- map: RidgeCV, same alpha grid; prediction rescaled to the mean norm of those trained rows;
- combination with pinyin exactly as `gm_full_ctx_py` (2 x unit(meaning) + unit(pinyin)), rescaled to the same trained-row
  norm; characters without an entry keep the mean initialization.

**Evaluation (all at once, no selection):** NLLB-600M and NLLB-3.3B on splits 1, 2, 3, plus NLLB-1.3B on split 1; Qwen2.5-32B
and Gemma-2-27B judges; compare `tr_full_ctx_py` vs `gm_full_ctx_py` (paired, character-clustered as in the paper) and
recovered share vs the matched 50-pair reference.

**Decision rule.** Primary: pooled recovered share on splits 2-3 (Qwen judge, both models). If `tr_full_ctx_py` beats
`gm_full_ctx_py` on that pooled share and is not worse on any of the 7 cells by more than the paper's +-3-point margin, it
becomes the recommended prior and the headline is restated with it, reporting all cells; otherwise it is reported as a
null in the appendix and the headline stays.
