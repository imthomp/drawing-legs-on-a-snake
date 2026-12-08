"""Amendment (2026-12-08, written AFTER the slice failed, BEFORE this run): measure the snake scorer's own noise floor.

The pre-declared slice check of audit/mtscore_metricx.py FAILED its tolerances (max 0.125, p99 0.085, delta error 0.012
on 64 pairs). Diagnosis: both scorers emit bf16-quantized logits, and every difference is a whole number of bf16 ulps
(49/128 identical, 57 at +/-1 ulp, max 5 ulps). That points to batch-composition nondeterminism, not a pairing bug.
This script does NOT change the verdict. It reruns the paper's own scorer (src/score_metricx.MetricX, unchanged) on the
same slice with different batch composition, and reports how far the paper's scorer disagrees with its own saved scores.
Interpretation fixed now: if the self-disagreement (in ulps) is of the same order as mtscore's (max about 5 ulps, about 60%
non-identical), the cross-check failure is attributable to bf16 noise. If the paper's scorer reproduces itself exactly,
the mtscore difference is real and must be traced.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score_metricx import MetricX  # noqa: E402

OUT = Path(sys.argv[1])
s = pd.read_parquet(OUT / "slice.parquet")


def ulp(x):
    return 2.0 ** (math.floor(math.log2(max(abs(x), 1e-30))) - 7)


mx = MetricX()
runs = {}
for name, order, bs in (("same_order_bs16", np.arange(len(s)), 16), ("reversed_bs8", np.arange(len(s))[::-1], 8),
                        ("bs1", np.arange(len(s)), 1)):
    sub = s.iloc[order]
    sc = mx.score(sub.src.tolist(), sub.hyp.tolist(), sub.ref.tolist(), bs=bs)
    got = pd.Series(sc, index=sub.index).sort_index()
    err = got - s.saved
    ulps = np.array([e / ulp(max(a, b)) for e, a, b in zip(err, got, s.saved)])
    piv = s.assign(x=got).pivot(index="idx", columns="arm", values="x")
    runs[name] = {
        "identical": int((err == 0).sum()), "n": len(s), "max_abs_err": float(err.abs().max()),
        "max_abs_ulps": float(np.abs(ulps).max()), "p99_abs_err": float(err.abs().quantile(0.99)),
        "paired_delta": float((piv["unk"] - piv["lora_mean_cjk"]).mean()),
    }
saved = s.pivot(index="idx", columns="arm", values="saved")
report = {"saved_paired_delta": float((saved["unk"] - saved["lora_mean_cjk"]).mean()), "runs": runs}
text = json.dumps(report, indent=2) + "\n"
(OUT / "noisefloor.json").write_text(text)
print(text, flush=True)
