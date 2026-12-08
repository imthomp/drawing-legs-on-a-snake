"""Independent MetricX-24 rerun of the paper's MetricX headline through mtscore (cross-check, not a pipeline change).

Checks WNllbBigLoraEmb: NLLB-3.3B with new CJK embeddings + LoRA (lora_mean_cjk) vs untouched (unk), affected held-out
sentences, MetricX-24 hybrid-large v2p6 reference-based. The paper's numbers come from src/score_metricx.py; mtscore
re-implements MetricX inference separately (own tokenization path, length-sorted batching), so agreement is evidence
that the scorer, the segment pairing and the delta are right. Raw MetricX is an error score (lower is better); the
paper flips the sign, so delta = mean(unk) - mean(lora_mean_cjk) on raw scores.

Tolerances were fixed before any mtscore score was seen. Both paths run bf16 on GPU with different batch composition,
so small per-segment numerical noise is expected; a pairing, EOS or reference bug moves scores by far more.
Stages: prepare -> slice (64 sentences x 2 arms) -> full (only if the slice passes).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/unk_v3/nllb-3.3B"
ARMS = {"unk": "unk", "lora_mean_cjk": "lora_mean_cjk"}  # arm -> condition prefix of the saved files
MACRO = "WNllbBigLoraEmb"  # NLLB-3.3B (plain WNllb* macros are NLLB-600M)
METRIC = "MetricX-24-L"  # mtscore registry name for google/metricx-24-hybrid-large-v2p6-bfloat16, reference-based
CHECKPOINT = "febb720e29a059df2e8af3ffd71dcdc9e0a24910"  # refs/main of the local HF cache (HF_HUB_OFFLINE)
SEGMENT_ATOL = 0.05  # raw MetricX units (range 0-25); bf16 batch noise is ~1e-2, real bugs are >> 0.1
SEGMENT_P99_ATOL = 0.02
DELTA_ATOL = 0.005  # the paper shows the delta to 2 decimals (+0.31)

# AMENDMENT 2 (2026-12-08, before the full run, after the slice FAILED the tolerances above and the noise-floor run).
# Both scorers output bf16-quantized logits; the paper's own scorer, rerun unchanged on the slice, disagreed with its saved
# scores by up to 8 bf16 ulps (0.125), p99 0.09, 53-57/128 identical (audit/mtscore_metricx_noisefloor.py). So the
# float tolerances above were wrong for this metric. The full stage is judged with these instead (`full_amended`):
AMENDED = {"max_ulps": 8, "min_identical_share": 0.35, "delta_atol": 0.01}


def paired_delta(frame, column):
    s = frame.pivot(index="idx", columns="arm", values=column)
    return float((s["unk"] - s["lora_mean_cjk"]).mean())  # sign-flipped: positive = lora_mean_cjk better


def prepare(out):
    from transformers import AutoTokenizer
    from unk_embedding_init import MODELS, cjk_range, load_heldout

    model = MODELS["nllb-3.3B"]
    tok = AutoTokenizer.from_pretrained(model["id"], **model["tok_kw"])
    unknown = {c for c in cjk_range() if tok.unk_token_id in tok(c, add_special_tokens=False)["input_ids"]}
    held = load_heldout()
    held = held[held.zh.map(lambda s: bool(unknown.intersection(s)))].reset_index(drop=True)
    sources, rows = {}, []
    for arm, cond in ARMS.items():
        mx_path = RES / f"{cond}_heldout_affected_metricx.json"
        mx = json.loads(mx_path.read_bytes())
        pred_path = RES / mx["source_file"]
        preds = json.loads(pred_path.read_bytes())["predictions"]
        sources[arm] = {
            "metricx_file": str(mx_path),
            "metricx_sha256": hashlib.sha256(mx_path.read_bytes()).hexdigest(),
            "predictions_file": str(pred_path),
            "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
        }
        assert len(held) == len(preds) == len(mx["metricx24"]), (arm, len(held), len(preds), len(mx["metricx24"]))
        for idx, (src, ref, hyp, score) in enumerate(zip(held.zh, held.en, preds, mx["metricx24"], strict=True)):
            assert isinstance(ref, str) and ref.strip() and np.isfinite(score) and 0 <= score <= 25
            rows.append((f"{arm}:{idx}", idx, arm, src, hyp, ref, "en", float(score)))
    full = pd.DataFrame(rows, columns=["key", "idx", "arm", "src", "hyp", "ref", "tgt_lang", "saved"])
    recorded = json.loads((ROOT / "results/ssot.json").read_text())[MACRO]["raw"]
    assert abs(paired_delta(full, "saved") - recorded) <= 1e-9, (paired_delta(full, "saved"), recorded)
    indices = np.linspace(0, len(held) - 1, min(64, len(held)), dtype=int)
    out.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out / "full.parquet", index=False)
    full[full.idx.isin(indices)].to_parquet(out / "slice.parquet", index=False)
    (out / "input_provenance.json").write_text(
        json.dumps(
            {
                "macro": MACRO,
                "recorded_delta": recorded,
                "metric": METRIC,
                "expected_checkpoint": CHECKPOINT,
                "files": sources,
                "slice_indices": indices.tolist(),
                "segment_atol": SEGMENT_ATOL,
                "segment_p99_atol": SEGMENT_P99_ATOL,
                "delta_atol": DELTA_ATOL,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"prepared {len(full)} items ({len(held)} pairs); recorded delta {recorded:.6f}", flush=True)


def ulp(x):
    import math

    return 2.0 ** (math.floor(math.log2(max(abs(x), 1e-30))) - 7)


def compare(out, stage):
    items = out / f"{stage}.parquet"
    expected = pd.read_parquet(items)
    mdir = out / stage / METRIC
    meta = json.loads((mdir / "meta.json").read_text())
    assert meta["complete"] and meta["model_revision"] == CHECKPOINT, (meta.get("complete"), meta["model_revision"])
    assert meta["items_sha256"] == hashlib.sha256(items.read_bytes()).hexdigest()
    scored = pd.concat(pd.read_parquet(p) for p in sorted(mdir.glob("part-*.parquet")))
    j = expected.merge(scored, on="key", how="outer", validate="one_to_one", indicator=True)
    assert j["_merge"].eq("both").all() and np.isfinite(j.score.to_numpy(dtype=float)).all()
    err = (j.score - j.saved).abs()
    saved_d, new_d = paired_delta(j, "saved"), paired_delta(j, "score")
    ulps = np.array([e / ulp(max(a, b)) for e, a, b in zip(err, j.score, j.saved, strict=True)])
    identical = float((err == 0).mean())
    report = {
        "macro": MACRO,
        "max_abs_ulps": float(np.abs(ulps).max()),
        "identical_share": identical,
        "stage": stage,
        "pairs": len(j) // 2,
        "segment_max_abs_error": float(err.max()),
        "segment_p99_abs_error": float(err.quantile(0.99)),
        "segment_mean_abs_error": float(err.mean()),
        "segments_over_tolerance": int((err > SEGMENT_ATOL).sum()),
        "saved_paired_delta": saved_d,
        "mtscore_paired_delta": new_d,
        "abs_delta_error": abs(saved_d - new_d),
        "tolerances": {"segment": SEGMENT_ATOL, "segment_p99": SEGMENT_P99_ATOL, "delta": DELTA_ATOL},
        "passed": bool(
            err.max() <= SEGMENT_ATOL and err.quantile(0.99) <= SEGMENT_P99_ATOL and abs(saved_d - new_d) <= DELTA_ATOL
        ),
        "mtscore_meta": meta,
    }
    if stage == "full":  # amendment 2 criteria (see AMENDED); the original float tolerances are still reported
        report["passed_original_tolerances"] = report["passed"]
        report["amended_criteria"] = AMENDED
        report["passed"] = bool(
            np.abs(ulps).max() <= AMENDED["max_ulps"]
            and identical >= AMENDED["min_identical_share"]
            and abs(saved_d - new_d) <= AMENDED["delta_atol"]
        )
    text = json.dumps(report, indent=2) + "\n"
    (out / f"{stage}_comparison.json").write_text(text)
    print(text, flush=True)
    if not report["passed"]:
        worst = j.assign(err=err).sort_values("err", ascending=False).head(10)[["key", "saved", "score", "err"]]
        print(worst.to_string(), flush=True)
        raise SystemExit("MetricX comparison exceeded the predeclared tolerance")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "slice", "full"])
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    prepare(a.out) if a.stage == "prepare" else compare(a.out, a.stage)
