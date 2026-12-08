# MetricX-24-L independent re-score (mtscore), 2026-12-08

Target: the paired delta for `WNllbBigLoraEmb` (NLLB-3.3B, mean(unk) − mean(lora_mean_cjk), 1,914 pairs), checkpoint
febb720e. Re-scored with ~/tools/mtscore, not with the paper's pipeline. Raw outputs are in
/nobackup/archive/usr/it238/drawing-legs-on-a-snake/audit_mtscore_metricx/.

## Outcome: FAILED both pre-declared criteria. The headline delta reproduces.

| | saved (paper) | mtscore | abs diff |
|---|---|---|---|
| paired delta (1,914 pairs) | 0.30540 | 0.30603 | 0.00063 |

Both values round to the paper's +0.31.

1. **Original float tolerances** (segment max 0.05, p99 0.02, delta 0.005). The 64-pair slice failed: max 0.125, p99
   0.085, delta error 0.012. The full set also failed: max 0.1875, p99 0.094, 465 segments > 0.05, delta error 0.0006.
2. **Noise floor** (`mtscore_metricx_noisefloor.py`). The paper's own `score_metricx.MetricX` was rerun on the slice
   with no changes. It also disagreed with its saved scores at the same scale: max 0.125, p99 0.06–0.09, 53–57/128 identical.
   Every score from both scorers lies on the bf16 grid. Changing the batch size or order moves scores by a few ulps.
   So the float tolerances were the wrong test for this metric.
3. **Amendment 2** (max 8 ulps, ≥35% identical, delta within 0.01). It was written before the full run and still **failed**,
   on max ulps (28.5). Only 2 of 3,828 segments exceed 8 ulps: lora_mean_cjk:1798 (0.0289 vs 0.0359) and unk:1554
   (0.0532 vs 0.0503). Both scores are near zero, where one ulp is tiny, and the absolute errors are under 0.007. The
   criterion was badly specified near zero. This is recorded rather than rewritten after the fact. Identical share was
   43.8% and the median is 1 ulp.

Verdict: no evidence of a pairing or scoring bug. The paper-facing delta agrees to 6e-4 on the full set. Segment-level
MetricX scores in this paper only reproduce to within bf16 batch noise, about ±0.1 absolute. Any per-segment MetricX
claim should allow for that.
