#!/usr/bin/env python3
"""
Generate results/ssot.json and latex/macros.tex from raw results CSVs.
Run from the project root: python3 scripts/generate_macros.py

Every number in latex/main.tex that comes from an experiment should have a
corresponding macro here. If you re-run experiments and update CSVs, re-run
this script to keep the paper in sync.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent


# ── I/O helpers ───────────────────────────────────────────────────────────────

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    print(f"  wrote {path}")


def write_tex(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  wrote {path}")


# ── number formatting ─────────────────────────────────────────────────────────

def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def fmt2(x):
    return f"{abs(x):.2f}"


def fmt3(x):
    return f"{abs(x):.3f}"


def fmt_dbleu_abs(x):
    """Absolute delta-BLEU: 1dp when ≥10, else 2dp."""
    ax = abs(x)
    return f"{ax:.1f}" if ax >= 10 else f"{ax:.2f}"


def latex_signed(x, fmt_abs):
    """Return LaTeX display string with proper math minus/plus sign."""
    if x < -0.00005:
        return f"$-${fmt_abs(x)}"
    if x > 0.00005:
        return f"$+${fmt_abs(x)}"
    return "0.000"


# ── macro registry ────────────────────────────────────────────────────────────

_macros = {}  # name -> {raw, display, source, note?}


def add(name, raw, display, source):
    _macros[name] = {"raw": raw, "display": str(display), "source": source}


def add_manual(name, raw, display, note=""):
    entry = {"raw": raw, "display": str(display), "source": "manual"}
    if note:
        entry["note"] = note
    _macros[name] = entry


# ── load raw data ─────────────────────────────────────────────────────────────

bootstrap = read_csv(ROOT / "results/pooled_bootstrap.csv")
probe_rows = read_csv(ROOT / "results/probing/probe_results.csv")
gloss_rows = read_csv(ROOT / "results/gloss_injection_results.csv")
aya_rows   = read_csv(ROOT / "results/llm_eval/judgments.csv")
qwen_rows  = read_csv(ROOT / "results/llm_eval/judgments_qwen32b.csv")
zhja_rows  = read_csv(ROOT / "zhja_results_ALL.csv")


def get_boot(model, rep, size, test_set="regular"):
    for r in bootstrap:
        if (r["model"] == model and r["rep"] == rep
                and int(r["train_size"]) == size and r["test_set"] == test_set):
            return r
    raise KeyError(f"bootstrap: {model}/{rep}/{size}/{test_set} not found")


def get_judge_counts(rows, mt_model, rep_b):
    sub = [r for r in rows if r["mt_model"] == mt_model and r["rep_b"] == rep_b]
    c = Counter(r["winner"] for r in sub if r.get("winner"))
    return c.get("A", 0), c.get("B", 0), c.get("EQUAL", 0)


# ── §4 / Table 1: main Zh→En results at n=1000 ───────────────────────────────

for mk, mc in [("Nllb", "nllb-600M"), ("Opus", "opus-mt")]:
    b_ref = get_boot(mc, "morphemes", 1000)  # baseline is same across reps
    bleu_base  = float(b_ref["bleu_base"])
    comet_base = float(b_ref["comet_base"])
    add(f"Main{mk}BaseBleu",  bleu_base,  fmt2(bleu_base),  "pooled_bootstrap.csv")
    add(f"Main{mk}BaseComet", comet_base, fmt3(comet_base), "pooled_bootstrap.csv")

    for rk, rc in [("Morph", "morphemes"), ("Sp", "sentencepiece"), ("Rad", "radicals")]:
        b = get_boot(mc, rc, 1000)
        bleu_rep   = float(b["bleu_rep"])
        bleu_d     = float(b["bleu_delta"])
        comet_rep  = float(b["comet_rep"])
        comet_d    = float(b["comet_delta"])
        add(f"Main{mk}{rk}Bleu",   bleu_rep,  fmt2(bleu_rep),                         "pooled_bootstrap.csv")
        add(f"Main{mk}{rk}DBleu",  bleu_d,    latex_signed(bleu_d,  fmt_dbleu_abs),   "pooled_bootstrap.csv")
        add(f"Main{mk}{rk}Comet",  comet_rep, fmt3(comet_rep),                        "pooled_bootstrap.csv")
        add(f"Main{mk}{rk}DComet", comet_d,   latex_signed(comet_d, fmt3),            "pooled_bootstrap.csv")


# ── §4 / Table 2: unseen-character test set at n=1000 ────────────────────────

for mk, mc in [("Nllb", "nllb-600M"), ("Opus", "opus-mt")]:
    b_ref = get_boot(mc, "morphemes", 1000, "unseen")
    add(f"Unseen{mk}BaseBleu",  float(b_ref["bleu_base"]),  fmt2(float(b_ref["bleu_base"])),  "pooled_bootstrap.csv")
    add(f"Unseen{mk}BaseComet", float(b_ref["comet_base"]), fmt3(float(b_ref["comet_base"])), "pooled_bootstrap.csv")
    for rk, rc in [("Morph", "morphemes"), ("Sp", "sentencepiece")]:
        b = get_boot(mc, rc, 1000, "unseen")
        add(f"Unseen{mk}{rk}Bleu",  float(b["bleu_rep"]),  fmt2(float(b["bleu_rep"])),  "pooled_bootstrap.csv")
        add(f"Unseen{mk}{rk}Comet", float(b["comet_rep"]), fmt3(float(b["comet_rep"])), "pooled_bootstrap.csv")


# ── §5 / Table 3: probing classifiers (averaged over all train sizes + seeds) ─

probe_agg = defaultdict(list)
for r in probe_rows:
    k = (r["model"], r["rep"], r["task"])
    probe_agg[k].append((float(r["accuracy"]), float(r["delta_acc"])))

for mk, mc in [("Opus", "opus-mt"), ("Nllb", "nllb-600M")]:
    for rk, rc in [("Base", "baseline"), ("Morph", "morphemes"),
                   ("Rad", "radicals"), ("Sp", "sentencepiece")]:
        for tk, tc in [("Freq", "frequency"), ("Pos", "pos")]:
            vals = probe_agg[(mc, rc, tc)]
            acc   = mean(v[0] for v in vals)
            delta = mean(v[1] for v in vals)
            pref  = f"Probe{mk}{rk}{tk}"
            add(pref + "Acc",  acc,   fmt3(acc),                        "probing/probe_results.csv")
            add(pref + "DAcc", delta, latex_signed(delta, fmt3),        "probing/probe_results.csv")


# ── §6 / Table 4: gloss injection ─────────────────────────────────────────────

def get_gloss(model, condition, stratum="all"):
    for r in gloss_rows:
        if r["model"] == model and r["condition"] == condition and r["stratum"] == stratum:
            return float(r["comet"])
    raise KeyError(f"gloss: {model}/{condition}/{stratum}")

for mk, mc in [("Nllb", "nllb-600M"), ("Opus", "opus-mt")]:
    ug = get_gloss(mc, "unglossed")
    ga = get_gloss(mc, "glossed_all")
    gt = get_gloss(mc, "glossed_transparent_only")
    add(f"Gloss{mk}UngloComet", ug,    fmt3(ug),                        "gloss_injection_results.csv")
    add(f"Gloss{mk}AllComet",   ga,    fmt3(ga),                        "gloss_injection_results.csv")
    add(f"Gloss{mk}AllDComet",  ga-ug, latex_signed(ga-ug, fmt3),       "gloss_injection_results.csv")
    add(f"Gloss{mk}TransComet", gt,    fmt3(gt),                        "gloss_injection_results.csv")
    add(f"Gloss{mk}TransDComet",gt-ug, latex_signed(gt-ug, fmt3),       "gloss_injection_results.csv")


# ── §7 / Table 5: LLM-as-judge ───────────────────────────────────────────────

for mk, mc in [("Nllb", "nllb-600M"), ("Opus", "opus-mt")]:
    for rk, rc in [("Morph", "morphemes"), ("Sp", "sentencepiece")]:
        for judge_key, rows in [("Aya", aya_rows), ("Qwen", qwen_rows)]:
            A, B, Eq = get_judge_counts(rows, mc, rc)
            add(f"Judge{judge_key}{mk}Vs{rk}A",  A,  str(A),  f"llm_eval/judgments{'_qwen32b' if judge_key=='Qwen' else ''}.csv")
            add(f"Judge{judge_key}{mk}Vs{rk}B",  B,  str(B),  f"llm_eval/judgments{'_qwen32b' if judge_key=='Qwen' else ''}.csv")
            add(f"Judge{judge_key}{mk}Vs{rk}Eq", Eq, str(Eq), f"llm_eval/judgments{'_qwen32b' if judge_key=='Qwen' else ''}.csv")

# Llama 3.1 8B: no CSV — values from paper (manual)
llama_vals = {
    ("Nllb", "Morph"): (44, 47,  5),
    ("Nllb", "Sp"):    (50, 38,  8),
    ("Opus", "Morph"): (47, 43,  5),
    ("Opus", "Sp"):    (47, 49,  0),
}
for (mk, rk), (A, B, Eq) in llama_vals.items():
    add_manual(f"JudgeLlama{mk}Vs{rk}A",  A,  str(A),  "no CSV for Llama 3.1 8B judge")
    add_manual(f"JudgeLlama{mk}Vs{rk}B",  B,  str(B),  "no CSV for Llama 3.1 8B judge")
    add_manual(f"JudgeLlama{mk}Vs{rk}Eq", Eq, str(Eq), "no CSV for Llama 3.1 8B judge")


# ── Appendix Table: full bootstrap across train sizes ─────────────────────────

for mk, mc in [("Nllb", "nllb-600M"), ("Opus", "opus-mt")]:
    for sk, si in [("Fifty", 50), ("TwoFifty", 250), ("K", 1000)]:
        # baseline values (same for any rep at a given size)
        b_ref = get_boot(mc, "morphemes", si)
        add(f"App{mk}Base{sk}Bleu",  float(b_ref["bleu_base"]),  fmt2(float(b_ref["bleu_base"])),  "pooled_bootstrap.csv")
        add(f"App{mk}Base{sk}Comet", float(b_ref["comet_base"]), fmt3(float(b_ref["comet_base"])), "pooled_bootstrap.csv")
        for rk, rc in [("Morph", "morphemes"), ("Sp", "sentencepiece"), ("Rad", "radicals")]:
            b = get_boot(mc, rc, si)
            add(f"App{mk}{rk}{sk}Bleu",   float(b["bleu_rep"]),   fmt2(float(b["bleu_rep"])),                        "pooled_bootstrap.csv")
            add(f"App{mk}{rk}{sk}DBleu",  float(b["bleu_delta"]), latex_signed(float(b["bleu_delta"]), fmt_dbleu_abs), "pooled_bootstrap.csv")
            add(f"App{mk}{rk}{sk}Comet",  float(b["comet_rep"]),  fmt3(float(b["comet_rep"])),                        "pooled_bootstrap.csv")
            add(f"App{mk}{rk}{sk}DComet", float(b["comet_delta"]),latex_signed(float(b["comet_delta"]), fmt3),         "pooled_bootstrap.csv")


# ── §4.3 cross-lingual Zh→Ja (in-text claims) ────────────────────────────────

zhja_agg = defaultdict(list)
for r in zhja_rows:
    k = (r["model"], r["representation"], int(r["train_size"]))
    zhja_agg[k].append((float(r["bleu"]), float(r["comet"])))

# Average ΔCOMET for NLLB radicals across train sizes (paper: -0.548)
nllb_zhja_deltas = []
for si in [50, 250, 500]:
    base_comet = mean(v[1] for v in zhja_agg[("nllb-600M", "baseline", si)])
    rad_comet  = mean(v[1] for v in zhja_agg[("nllb-600M", "radicals",  si)])
    nllb_zhja_deltas.append(rad_comet - base_comet)
zhja_avg_d = mean(nllb_zhja_deltas)
add("ZhJaNllbRadAvgDComet", zhja_avg_d, latex_signed(zhja_avg_d, fmt3), "zhja_results_ALL.csv")

# Average ΔCOMET for Zh→En NLLB radicals (for comparison claim; paper: -0.458)
zhen_deltas = [float(get_boot("nllb-600M", "radicals", si)["comet_delta"]) for si in [50, 250, 1000]]
zhen_avg_d = mean(zhen_deltas)
add("ZhEnNllbRadAvgDComet", zhen_avg_d, latex_signed(zhen_avg_d, fmt3), "pooled_bootstrap.csv")


# ── §4.4 selective decomposition (in-text, no CSV) ───────────────────────────

add_manual("SelectNllbRadDComet",  -0.10, "$-$0.10",
           "text claim; no CSV for selective — run selective bootstrap to verify")
add_manual("SelectOpusRadDComet",  -0.15, "$-$0.15",
           "text claim; no CSV for selective — run selective bootstrap to verify")


# ── §4 inflation artifact narrative (corpus vs. sentence BLEU example) ────────

add_manual("InflationNllbMorphTwoFiftyCorpusDBleu", -0.25, "$-$0.25",
           "narrative example: corpus BLEU drop for NLLB morphemes n=250")
add_manual("InflationNllbMorphTwoFiftySentDBleu",   -0.52, "$-$0.52",
           "narrative example: sentence BLEU drop for NLLB morphemes n=250")


# ── §8 discussion (in-text claims from main table) ────────────────────────────

# "SentencePiece ... COMET Δ ≈ -0.007 for NLLB" → use n=1000 value
nllb_sp_d = float(get_boot("nllb-600M", "sentencepiece", 1000)["comet_delta"])
add("DiscNllbSpKDComet", nllb_sp_d, latex_signed(nllb_sp_d, fmt3), "pooled_bootstrap.csv")


# ── §5 probing: majority baselines and Δ-of-Δ comparisons ───────────────────

# Majority-class baselines from the CSV (stored per row)
freq_maj_vals = [float(r["majority_baseline"]) for r in probe_rows if r["task"] == "frequency"]
pos_maj_vals  = [float(r["majority_baseline"]) for r in probe_rows if r["task"] == "pos"]
freq_maj = mean(freq_maj_vals)
pos_maj  = mean(pos_maj_vals)
add("ProbeMajFreq", freq_maj, fmt3(freq_maj), "probing/probe_results.csv")
add("ProbeMajPos",  pos_maj,  fmt3(pos_maj),  "probing/probe_results.csv")
# POS majority as a percentage (for caption text "73% of tokens")
add_manual("ProbePosNounPct", 73, "73",
           "NOUN fraction ≈ 73%; derived from POS majority baseline 0.7273")

# Δ-of-Δ for radicals vs. baseline (opus-mt): how much worse radicals are than baseline
opus_base_freq_d = mean(v[1] for v in probe_agg[("opus-mt", "baseline", "frequency")])
opus_rad_freq_d  = mean(v[1] for v in probe_agg[("opus-mt", "radicals",  "frequency")])
opus_base_pos_d  = mean(v[1] for v in probe_agg[("opus-mt", "baseline", "pos")])
opus_rad_pos_d   = mean(v[1] for v in probe_agg[("opus-mt", "radicals",  "pos")])
add("ProbeOpusRadVsBaseFreqDDAcc", opus_rad_freq_d - opus_base_freq_d,
    latex_signed(opus_rad_freq_d - opus_base_freq_d, fmt3),
    "probing/probe_results.csv")
add("ProbeOpusRadVsBasePosDAcc",  opus_rad_pos_d - opus_base_pos_d,
    latex_signed(opus_rad_pos_d - opus_base_pos_d, fmt3),
    "probing/probe_results.csv")


# ── §4.3 Zh→Ja NLLB baseline COMET (the "0.83" BLEU-catastrophe claim) ───────

nllb_base_zhja_250 = mean(float(r["comet"]) for r in zhja_rows
                          if r["model"] == "nllb-600M"
                          and r["representation"] == "baseline"
                          and int(r["train_size"]) == 250)
add("ZhJaNllbBaseTwoFiftyComet", nllb_base_zhja_250,
    f"{nllb_base_zhja_250:.2f}", "zhja_results_ALL.csv")


# ── Table 1 caption: min bootstrap p-value for morphemes/SP ──────────────────

boot_p_morph_sp = [float(r["comet_p"]) for r in bootstrap
                   if r["rep"] in ("morphemes", "sentencepiece")
                   and r["test_set"] == "regular"]
min_p = min(boot_p_morph_sp)
# Display as lower bound "0.46" (floor to 2dp)
import math
min_p_floor = math.floor(min_p * 100) / 100
add("BootMinPMorphSP", min_p, f"{min_p_floor:.2f}", "pooled_bootstrap.csv")


# ── design constants ──────────────────────────────────────────────────────────

add_manual("NSeeds",           5,    "5",    "experimental design")
add_manual("NBootstrapB",      1000, "1000", "experimental design")
add_manual("TrainSizeMin",     50,   "50",   "experimental design")
add_manual("TrainSizeMax",     1000, "1000", "experimental design")
add_manual("NModelSizeConds",  20,   "20",   "2 models × 10 size conditions (5 sizes × 2 test sets, approx)")


# ── write outputs ─────────────────────────────────────────────────────────────

ssot = {name: info for name, info in sorted(_macros.items())}
write_json(ROOT / "results/ssot.json", ssot)

tex_lines = [
    "% AUTO-GENERATED by scripts/generate_macros.py — do not edit by hand.",
    "% Re-generate with: python3 scripts/generate_macros.py",
    "% Source of truth: results/ssot.json",
    "",
]
for name in sorted(_macros.keys()):
    display = _macros[name]["display"]
    tex_lines.append(f"\\newcommand{{\\{name}}}{{{display}}}")

write_tex(ROOT / "latex/macros.tex", tex_lines)
print(f"\nTotal: {len(_macros)} macros")
