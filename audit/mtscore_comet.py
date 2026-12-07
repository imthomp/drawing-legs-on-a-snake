"""Prepare and verify a two-arm COMET-22 rerun on saved translations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARM_FILES = {
    "unk": "unk_heldout_affected_step0.json",
    "lora_mean_cjk": "lora_mean_cjk_heldout_affected_step30685.json",
}
MACRO = "VNllbBigHeldLoraEmb"
CHECKPOINT = "2760a223ac957f30acfb18c8aa649b01cf1d75f2"
SEGMENT_ATOL = 1e-4
DELTA_ATOL = 1e-5


def paired_delta(frame, column):
    scores = frame.pivot(index="idx", columns="arm", values=column)
    return float((scores["lora_mean_cjk"] - scores["unk"]).mean())


def prepare(out):
    from transformers import AutoTokenizer
    from unk_embedding_init import MODELS, cjk_range, load_heldout

    model = MODELS["nllb-3.3B"]
    tok = AutoTokenizer.from_pretrained(model["id"], **model["tok_kw"])
    unknown = {
        c for c in cjk_range()
        if tok.unk_token_id in tok(c, add_special_tokens=False)["input_ids"]
    }
    held = load_heldout()
    held = held[held.zh.map(lambda source: bool(unknown.intersection(source)))].reset_index(drop=True)
    sources = {}
    rows = []
    for arm, filename in ARM_FILES.items():
        path = ROOT / "results/unk_v3/nllb-3.3B" / filename
        raw = path.read_bytes()
        sources[arm] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
        saved = json.loads(raw)
        assert len(held) == len(saved["predictions"]) == len(saved["comet_scores"])
        for idx, (src, ref, hyp, score) in enumerate(zip(
            held.zh, held.en, saved["predictions"], saved["comet_scores"], strict=True
        )):
            assert isinstance(ref, str) and ref.strip() and np.isfinite(score)
            rows.append((f"{arm}:{idx}", idx, arm, src, hyp, ref, "en", score))

    full = pd.DataFrame(rows, columns=["key", "idx", "arm", "src", "hyp", "ref", "tgt_lang", "saved"])
    recorded_delta = json.loads((ROOT / "results/ssot.json").read_text())[MACRO]["raw"]
    assert abs(paired_delta(full, "saved") - recorded_delta) <= 1e-12
    indices = np.linspace(0, len(held) - 1, min(64, len(held)), dtype=int)
    full.to_parquet(out / "full.parquet", index=False)
    full[full.idx.isin(indices)].to_parquet(out / "slice.parquet", index=False)
    (out / "input_provenance.json").write_text(json.dumps({
        "macro": MACRO, "recorded_delta": recorded_delta, "expected_checkpoint": CHECKPOINT,
        "prediction_files": sources, "slice_indices": indices.tolist(),
        "segment_atol": SEGMENT_ATOL, "delta_atol": DELTA_ATOL,
    }, indent=2) + "\n")


def compare(out, stage):
    expected_file = out / f"{stage}.parquet"
    expected = pd.read_parquet(expected_file)
    metric = out / stage / "COMET-22"
    meta = json.loads((metric / "meta.json").read_text())
    assert meta["complete"] and meta["model_revision"] == CHECKPOINT
    assert meta["items_sha256"] == hashlib.sha256(expected_file.read_bytes()).hexdigest()
    scored = pd.concat(pd.read_parquet(part) for part in sorted(metric.glob("part-*.parquet")))
    joined = expected.merge(scored, on="key", how="outer", validate="one_to_one", indicator=True)
    assert joined["_merge"].eq("both").all() and np.isfinite(joined.score.to_numpy(dtype=float)).all()
    errors = (joined.score - joined.saved).abs()
    saved_delta = paired_delta(joined, "saved")
    new_delta = paired_delta(joined, "score")
    report = {
        "pairs": len(joined) // 2,
        "segment_max_abs_error": float(errors.max()),
        "segment_mean_abs_error": float(errors.mean()),
        "segments_over_tolerance": int((errors > SEGMENT_ATOL).sum()),
        "saved_paired_delta": saved_delta,
        "mtscore_paired_delta": new_delta,
        "abs_delta_error": abs(saved_delta - new_delta),
        "passed": bool(errors.max() <= SEGMENT_ATOL and abs(saved_delta - new_delta) <= DELTA_ATOL),
        "mtscore_meta": meta,
    }
    serialized = json.dumps(report, indent=2) + "\n"
    (out / f"{stage}_comparison.json").write_text(serialized)
    print(serialized, flush=True)
    if not report["passed"]:
        raise SystemExit("COMET comparison exceeded the predeclared tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "slice", "full"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.out)
    else:
        compare(args.out, args.stage)
