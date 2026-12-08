#!/usr/bin/env python3
"""
Generate results/ssot.json and latex/macros.tex from raw results CSVs.
Run from the project root: python3 src/legacy/generate_macros_v1.py

Every number in latex/main.tex that comes from an experiment should have a
corresponding macro here. If you re-run experiments and update CSVs, re-run
this script to keep the paper in sync.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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
zhja_rows  = read_csv(ROOT / "results/legacy/zhja_results_ALL.csv")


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
add("ZhJaNllbRadAvgDComet", zhja_avg_d, latex_signed(zhja_avg_d, fmt3), "results/legacy/zhja_results_ALL.csv")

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
    f"{nllb_base_zhja_250:.2f}", "results/legacy/zhja_results_ALL.csv")


# ── Table 1 caption: min bootstrap p-value for morphemes/SP ──────────────────

boot_p_morph_sp = [float(r["comet_p"]) for r in bootstrap
                   if r["rep"] in ("morphemes", "sentencepiece")
                   and r["test_set"] == "regular"]
min_p = min(boot_p_morph_sp)
# Display as lower bound "0.46" (floor to 2dp)
import math
min_p_floor = math.floor(min_p * 100) / 100
add("BootMinPMorphSP", min_p, f"{min_p_floor:.2f}", "pooled_bootstrap.csv")


# ── §5.1 Frequency-control probe (probe_frequency_control.py) ───────────────────

freq_ctrl_rows = read_csv(ROOT / "results/probing/frequency_control_results.csv")

for model_key, macro_prefix in [("opus-mt", "FreqCtrlOpus"), ("nllb-600M", "FreqCtrlNllb")]:
    full_row  = next(r for r in freq_ctrl_rows if r["model"] == model_key and r["analysis"] == "full")
    fonly_row = next(r for r in freq_ctrl_rows if r["model"] == model_key and r["analysis"] == "freq_only")
    full_acc  = float(full_row["probe_acc"])
    fonly_acc = float(fonly_row["probe_acc"])
    chance    = float(full_row["chance"])
    add(macro_prefix + "FullAcc",  full_acc,  f"{full_acc*100:.1f}\\%",  "probing/frequency_control_results.csv")
    add(macro_prefix + "FreqAcc",  fonly_acc, f"{fonly_acc*100:.1f}\\%", "probing/frequency_control_results.csv")
    add(macro_prefix + "FreqMult", float(round(fonly_acc / chance)), str(round(fonly_acc / chance)),
        "probing/frequency_control_results.csv")
    add(macro_prefix + "Delta",    full_acc - fonly_acc,
        f"{(full_acc - fonly_acc)*100:.1f}\\%pp", "probing/frequency_control_results.csv")

# Quintile min/max (opus-mt for reporting)
opus_strat = [r for r in freq_ctrl_rows if r["model"] == "opus-mt" and r["analysis"] == "stratified"]
q_accs = [float(r["probe_acc"]) for r in opus_strat]
add("FreqCtrlOpusQMin", min(q_accs), f"{min(q_accs)*100:.1f}\\%", "probing/frequency_control_results.csv")
add("FreqCtrlOpusQMax", max(q_accs), f"{max(q_accs)*100:.1f}\\%", "probing/frequency_control_results.csv")


# ── §5.1 Kangxi radical probe (probe_radicals.py → probe_radicals_results.csv) ─

kangxi_rows = read_csv(ROOT / "results/probing/probe_radicals_results.csv")
kangxi = {r["model"]: r for r in kangxi_rows}

for model_key, macro_prefix in [("opus-mt", "KangxiOpus"), ("nllb-600M", "KangxiNllb")]:
    r = kangxi[model_key]
    acc      = float(r["probe_acc"])
    chance   = float(r["chance"])
    scramble = float(r["scrambled_acc"])
    mult     = round(acc / chance)
    add(macro_prefix + "Acc",      acc,      f"{acc*100:.2f}\\%",   "probing/probe_radicals_results.csv")
    add(macro_prefix + "Chance",   chance,   f"{chance*100:.2f}\\%","probing/probe_radicals_results.csv")
    add(macro_prefix + "Scramble", scramble, f"{scramble*100:.1f}\\%","probing/probe_radicals_results.csv")
    add(macro_prefix + "Mult",     float(mult), f"{mult}",          "probing/probe_radicals_results.csv")

# Shared chance (same for both models — 1/204)
kangxi_chance = float(kangxi["opus-mt"]["chance"])
add("KangxiChance",   kangxi_chance, f"{kangxi_chance*100:.2f}\\%", "probing/probe_radicals_results.csv")
add("KangxiNRadicals", float(kangxi["opus-mt"]["n_radicals"]),
    str(kangxi["opus-mt"]["n_radicals"]), "probing/probe_radicals_results.csv")

# ── §5.1 Generalist model probe (probe_generalist_models.py) ─────────────────────

gen_rows = read_csv(ROOT / "results/probing/generalist_probe_results.csv")
gen      = {r["model"]: r for r in gen_rows}

for label, macro_prefix in [("mBERT", "GenMbert"), ("XLM-R-L", "GenXlmr"), ("mDeBERTa", "GenMdeberta")]:
    if label not in gen:
        continue
    r    = gen[label]
    acc  = float(r["probe_acc"])
    mult = int(float(r["times_chance"]))
    scr  = float(r["scrambled_acc"])
    add(macro_prefix + "Acc",  acc,  f"{acc*100:.1f}\\%",  "probing/generalist_probe_results.csv")
    add(macro_prefix + "Mult", float(mult), str(mult),     "probing/generalist_probe_results.csv")
    add(macro_prefix + "Scr",  scr,  f"{scr*100:.1f}\\%", "probing/generalist_probe_results.csv")


# ── §5.1 Layer-wise probe (probe_radicals_layers.py → probe_layers_results.csv) ─

layer_rows = read_csv(ROOT / "results/probing/probe_layers_results.csv")

for model_key, macro_prefix in [("opus-mt", "LayerOpus"), ("nllb-600M", "LayerNllb")]:
    model_layers = [r for r in layer_rows if r["model"] == model_key]
    embed_row = next(r for r in model_layers if r["layer_label"] == "embed")
    final_row = max(model_layers, key=lambda r: int(r["layer_idx"]))
    peak_row  = max(model_layers, key=lambda r: float(r["probe_acc"]))
    add(macro_prefix + "EmbedAcc", float(embed_row["probe_acc"]),
        f"{float(embed_row['probe_acc'])*100:.1f}\\%", "probing/probe_layers_results.csv")
    add(macro_prefix + "FinalAcc", float(final_row["probe_acc"]),
        f"{float(final_row['probe_acc'])*100:.1f}\\%", "probing/probe_layers_results.csv")
    add(macro_prefix + "PeakAcc",  float(peak_row["probe_acc"]),
        f"{float(peak_row['probe_acc'])*100:.1f}\\%",  "probing/probe_layers_results.csv")


# ── Cross-script probe (probe_crossscript.py) ────────────────────────────────

cs_rows = read_csv(ROOT / "results/probing/crossscript_probe_results.csv")

def get_cs(language, model_label):
    for r in cs_rows:
        if r["language"] == language and r["model"] == model_label:
            return r
    raise KeyError(f"crossscript: {language}/{model_label}")

_cs_partitions = [
    ("Chinese",      "ChinaAll"),
    ("Japanese-all", "JaAll"),
    ("Japanese-excl","JaExcl"),
    ("Korean-all",   "KoAll"),
    ("Korean-excl",  "KoExcl"),
]
for lang, lk in _cs_partitions:
    for model_label, mk in [("mBERT", "Mbert"), ("XLM-R-L", "Xlmr")]:
        r = get_cs(lang, model_label)
        acc  = float(r["probe_acc"])
        mult = int(r["times_chance"])
        scr  = float(r["scrambled_acc"])
        pref = f"CS{lk}{mk}"
        add(pref + "Acc",  acc,          f"{acc*100:.1f}\\%",  "probing/crossscript_probe_results.csv")
        add(pref + "Mult", float(mult),  str(mult),            "probing/crossscript_probe_results.csv")
        add(pref + "Scr",  scr,          f"{scr*100:.1f}\\%",  "probing/crossscript_probe_results.csv")


# Cross-script summary stats
_cs_scr_vals = [float(r["scrambled_acc"]) for r in cs_rows]
_cs_mult_vals = [int(r["times_chance"]) for r in cs_rows]
add("CSMaxScr",  max(_cs_scr_vals), f"{max(_cs_scr_vals)*100:.1f}\\%", "probing/crossscript_probe_results.csv")
add("CSMultMin", min(_cs_mult_vals), str(min(_cs_mult_vals)),           "probing/crossscript_probe_results.csv")
add("CSMultMax", max(_cs_mult_vals), str(max(_cs_mult_vals)),           "probing/crossscript_probe_results.csv")


# ── Confusion matrix + drift test (probe_confusion.py) ───────────────────────

_drift_rows = read_csv(ROOT / "results/probing/probe_drift_results.csv")
_drift_in_vocab = [r for r in _drift_rows if r["in_vocab"] in ("True", "1", True)]
_drift_total  = len(_drift_in_vocab)
_drift_correct = sum(1 for r in _drift_in_vocab if r["probe_correct"] in ("True", "1", True))
_drift_semantic = _drift_total - _drift_correct
add("DriftTotal",       float(_drift_total),    str(_drift_total),
    "probing/probe_drift_results.csv")
add("DriftRadicalN",    float(_drift_correct),  str(_drift_correct),
    "probing/probe_drift_results.csv")
add("DriftSemanticN",   float(_drift_semantic), str(_drift_semantic),
    "probing/probe_drift_results.csv")
add("DriftSemanticPct", 100.0 * _drift_semantic / max(_drift_total, 1),
    f"{100*_drift_semantic//max(_drift_total,1):d}\\%",
    "probing/probe_drift_results.csv")

_top_conf = read_csv(ROOT / "results/probing/probe_top_confusions.csv")
_top1 = _top_conf[0] if _top_conf else {}
add("ConfTopPairN", float(_top1.get("total_confusions", 0)),
    str(_top1.get("total_confusions", "")),
    "probing/probe_top_confusions.csv")


# ── Phonetic radical probe (probe_phonetic_radical.py) ───────────────────────

_phono_rows = read_csv(ROOT / "results/probing/probe_phonetic_results.csv")
_phono = {r["condition"]: r for r in _phono_rows}

def _get_phono(cond):
    r = _phono.get(cond, {})
    return float(r.get("probe_acc", "nan")), float(r.get("times_chance", "nan")), int(float(r.get("n_classes", 0)))

_p_sem_acc, _p_sem_mult, _p_sem_n   = _get_phono("semantic_radical_control")
_p_scr_acc, _p_scr_mult, _p_scr_n   = _get_phono("phonetic_scrambled")
_p_acc,     _p_mult,     _p_n        = _get_phono("phonetic_series")

_phono_n_chars = int(float(_phono.get("phonetic_series", {}).get("n_chars", 0)))

add("PhoneticN",          float(_phono_n_chars), str(_phono_n_chars),
    "probing/probe_phonetic_results.csv")
add("PhoneticNSeries",    float(_p_n),  str(_p_n),
    "probing/probe_phonetic_results.csv")
add("PhoneticSemCtrlAcc", _p_sem_acc,   f"{_p_sem_acc*100:.1f}\\%",
    "probing/probe_phonetic_results.csv")
add("PhoneticSemCtrlMult", _p_sem_mult, f"{_p_sem_mult:.1f}",
    "probing/probe_phonetic_results.csv")
add("PhoneticScrMult",    _p_scr_mult,  f"{_p_scr_mult:.1f}",
    "probing/probe_phonetic_results.csv")
add("PhoneticAcc",        _p_acc,       f"{_p_acc*100:.1f}\\%",
    "probing/probe_phonetic_results.csv")
add("PhoneticMult",       _p_mult,      f"{_p_mult:.1f}",
    "probing/probe_phonetic_results.csv")


# ── Japanese zero-shot MT ─────────────────────────────────────────────────────

ja_rows = read_csv(ROOT / "results/japanese_zeroshot_results.csv")

def get_ja(rep):
    for r in ja_rows:
        if r["representation"] == rep:
            return r
    raise KeyError(f"japanese_zeroshot: {rep}")

ja_base = get_ja("baseline")
ja_rad  = get_ja("radicals")
ja_base_comet = float(ja_base["comet"])
ja_rad_comet  = float(ja_rad["comet"])
ja_base_bleu  = float(ja_base["bleu"])
ja_rad_bleu   = float(ja_rad["bleu"])

add("JaZeroBaseComet",  ja_base_comet,                   f"{ja_base_comet:.3f}", "japanese_zeroshot_results.csv")
add("JaZeroRadComet",   ja_rad_comet,                    f"{ja_rad_comet:.3f}",  "japanese_zeroshot_results.csv")
add("JaZeroRadDComet",  ja_rad_comet - ja_base_comet,
    latex_signed(ja_rad_comet - ja_base_comet, fmt3),                            "japanese_zeroshot_results.csv")
add("JaZeroRadDCometAbs", abs(ja_rad_comet - ja_base_comet),
    fmt3(abs(ja_rad_comet - ja_base_comet)),                                     "japanese_zeroshot_results.csv")
add("JaZeroBaseBleu",   ja_base_bleu,                    f"{ja_base_bleu:.1f}",  "japanese_zeroshot_results.csv")
add("JaZeroRadBleu",    ja_rad_bleu,                     f"{ja_rad_bleu:.1f}",   "japanese_zeroshot_results.csv")


# ── Concept erasure (concept_erasure.py) ──────────────────────────────────────

ce_rows = read_csv(ROOT / "results/concept_erasure_results.csv")

def get_ce(condition):
    for r in ce_rows:
        if r["condition"] == condition:
            return r
    raise KeyError(f"concept_erasure: {condition}")

ce_base  = get_ce("baseline")
ce_embed = get_ce("erased_embed")
ce_rand  = get_ce("random_subspace") if any(r["condition"] == "random_subspace" for r in ce_rows) else None
ce_l1    = get_ce("erased_layer1")
ce_l2    = get_ce("erased_layer2")
ce_l3    = get_ce("erased_layer3")
ce_l4    = get_ce("erased_layer4")
ce_l5    = get_ce("erased_layer5")
ce_l6    = get_ce("erased_layer6")
ce_all   = get_ce("erased_all")

ce_base_comet  = float(ce_base["comet"])
ce_base_std    = float(ce_base["comet_std"])
ce_embed_comet = float(ce_embed["comet"])
ce_embed_std   = float(ce_embed["comet_std"])
ce_l1_comet    = float(ce_l1["comet"])
ce_l2_comet    = float(ce_l2["comet"])
ce_l3_comet    = float(ce_l3["comet"])
ce_l4_comet    = float(ce_l4["comet"])
ce_l5_comet    = float(ce_l5["comet"])
ce_l6_comet    = float(ce_l6["comet"])
ce_all_comet   = float(ce_all["comet"])
ce_all_std     = float(ce_all["comet_std"])

SRC = "concept_erasure_results.csv"
add("CEBaseComet",         ce_base_comet,  fmt3(ce_base_comet),  SRC)
add("CEBaseStd",           ce_base_std,    fmt3(ce_base_std),    SRC)
add("CEEmbedStd",          ce_embed_std,   fmt3(ce_embed_std),   SRC)
add("CEEmbedComet",        ce_embed_comet, fmt3(ce_embed_comet), SRC)
add("CEEmbedDComet",       ce_embed_comet - ce_base_comet,
    latex_signed(ce_embed_comet - ce_base_comet, fmt3),          SRC)
add("CEEmbedDCometAbs",    abs(ce_embed_comet - ce_base_comet),
    fmt3(abs(ce_embed_comet - ce_base_comet)),                   SRC)
add("CEFirstLayerComet",   ce_l1_comet,    fmt3(ce_l1_comet),    SRC)
add("CEFirstLayerDComet",  ce_l1_comet - ce_base_comet,
    latex_signed(ce_l1_comet - ce_base_comet, fmt3),             SRC)
add("CESecondLayerComet",  ce_l2_comet,    fmt3(ce_l2_comet),    SRC)
add("CESecondLayerDComet", ce_l2_comet - ce_base_comet,
    latex_signed(ce_l2_comet - ce_base_comet, fmt3),             SRC)
add("CEThirdLayerComet",   ce_l3_comet,    fmt3(ce_l3_comet),    SRC)
add("CEThirdLayerDComet",  ce_l3_comet - ce_base_comet,
    latex_signed(ce_l3_comet - ce_base_comet, fmt3),             SRC)
add("CEFourthLayerComet",  ce_l4_comet,    fmt3(ce_l4_comet),    SRC)
add("CEFourthLayerDComet", ce_l4_comet - ce_base_comet,
    latex_signed(ce_l4_comet - ce_base_comet, fmt3),             SRC)
add("CEFifthLayerComet",   ce_l5_comet,    fmt3(ce_l5_comet),    SRC)
add("CEFifthLayerDComet",  ce_l5_comet - ce_base_comet,
    latex_signed(ce_l5_comet - ce_base_comet, fmt3),             SRC)
add("CELastLayerComet",    ce_l6_comet,    fmt3(ce_l6_comet),    SRC)
add("CELastLayerDComet",   ce_l6_comet - ce_base_comet,
    latex_signed(ce_l6_comet - ce_base_comet, fmt3),             SRC)
add("CEAllComet",          ce_all_comet,   fmt3(ce_all_comet),   SRC)
add("CEAllDComet",         ce_all_comet - ce_base_comet,
    latex_signed(ce_all_comet - ce_base_comet, fmt3),            SRC)
add("CEAllDCometAbs",      abs(ce_all_comet - ce_base_comet),
    fmt3(abs(ce_all_comet - ce_base_comet)),                     SRC)
add("CEAllStd",            ce_all_std,     fmt3(ce_all_std),     SRC)

if ce_rand is not None:
    ce_rand_comet = float(ce_rand["comet"])
    add("CometRandomSubspace",    ce_rand_comet,                        fmt3(ce_rand_comet),   SRC)
    add("CometRandomSubspaceStd", float(ce_rand["comet_std"]),          fmt3(float(ce_rand["comet_std"])), SRC)
    add("CometRandomSubspaceDiff", ce_rand_comet - float(ce_embed["comet"]),
        latex_signed(ce_rand_comet - float(ce_embed["comet"]), fmt3),                          SRC)


# ── Concept erasure — NLLB-600M replication (concept_erasure_nllb.py) ─────────

nce_rows = read_csv(ROOT / "results/concept_erasure_nllb_results.csv")

def get_nce(condition):
    for r in nce_rows:
        if r["condition"] == condition:
            return r
    raise KeyError(f"concept_erasure_nllb: {condition}")

nce_base  = get_nce("baseline")
nce_embed = get_nce("erased_embed")
nce_l1    = get_nce("erased_layer1")
nce_l6    = get_nce("erased_layer6")
nce_all   = get_nce("erased_all")

nce_base_comet  = float(nce_base["comet"])
nce_embed_comet = float(nce_embed["comet"])
nce_l1_comet    = float(nce_l1["comet"])
nce_l6_comet    = float(nce_l6["comet"])
nce_all_comet   = float(nce_all["comet"])

add("NLLBCEBaseComet",      nce_base_comet,  fmt3(nce_base_comet),  "concept_erasure_nllb_results.csv")
add("NLLBCEEmbedComet",     nce_embed_comet, fmt3(nce_embed_comet), "concept_erasure_nllb_results.csv")
add("NLLBCEEmbedDComet",    nce_embed_comet - nce_base_comet,
    latex_signed(nce_embed_comet - nce_base_comet, fmt3),           "concept_erasure_nllb_results.csv")
add("NLLBCEEmbedDCometAbs", abs(nce_embed_comet - nce_base_comet),
    fmt3(abs(nce_embed_comet - nce_base_comet)),                    "concept_erasure_nllb_results.csv")
add("NLLBCEFirstLayerComet",  nce_l1_comet,    fmt3(nce_l1_comet),   "concept_erasure_nllb_results.csv")
add("NLLBCEFirstLayerDComet",nce_l1_comet - nce_base_comet,
    latex_signed(nce_l1_comet - nce_base_comet, fmt3),             "concept_erasure_nllb_results.csv")
add("NLLBCEMidLayerComet",   nce_l6_comet,    fmt3(nce_l6_comet),   "concept_erasure_nllb_results.csv")
add("NLLBCEMidLayerDComet",  nce_l6_comet - nce_base_comet,
    latex_signed(nce_l6_comet - nce_base_comet, fmt3),             "concept_erasure_nllb_results.csv")
add("NLLBCEAllComet",       nce_all_comet,   fmt3(nce_all_comet),   "concept_erasure_nllb_results.csv")
add("NLLBCEAllDComet",      nce_all_comet - nce_base_comet,
    latex_signed(nce_all_comet - nce_base_comet, fmt3),             "concept_erasure_nllb_results.csv")
add("NLLBCEAllDCometAbs",   abs(nce_all_comet - nce_base_comet),
    fmt3(abs(nce_all_comet - nce_base_comet)),                      "concept_erasure_nllb_results.csv")


# ── Activation patching (activation_patching.py) ─────────────────────────────

ap_rows = read_csv(ROOT / "results/activation_patching_results.csv")

def get_ap(condition):
    for r in ap_rows:
        if r["condition"] == condition:
            return r
    raise KeyError(f"activation_patching: {condition}")

ap_base = get_ap("baseline")
ap_rad  = get_ap("radical_no_patch")
ap_base_comet = float(ap_base["comet"])
ap_rad_comet  = float(ap_rad["comet"])

add("APBaseComet",  ap_base_comet,  fmt3(ap_base_comet),  "activation_patching_results.csv")
add("APRadComet",   ap_rad_comet,   fmt3(ap_rad_comet),   "activation_patching_results.csv")
add("APRadDComet",  ap_rad_comet - ap_base_comet,
    latex_signed(ap_rad_comet - ap_base_comet, fmt3),     "activation_patching_results.csv")

# Patching range across all layers
_patch_comets = [float(r["comet"]) for r in ap_rows
                 if r["condition"].startswith("patched_")]
add("APPatchMin", min(_patch_comets), f"{min(_patch_comets):.2f}", "activation_patching_results.csv")
add("APPatchMax", max(_patch_comets), f"{max(_patch_comets):.2f}", "activation_patching_results.csv")


# ── LoRA fine-tuning hyperparameters (from src/legacy/finetune_experiment_v6.py) ─────

add_manual("LoraR",            16,    "16",     "finetune_experiment_v6.py")
add_manual("LoraAlpha",        32,    "32",     "finetune_experiment_v6.py")
add_manual("LoraDropout",      0.1,   "0.1",    "finetune_experiment_v6.py")
add_manual("LoraTargetModules","q_proj, v_proj", "\\texttt{q\\_proj}, \\texttt{v\\_proj}",
                                                  "finetune_experiment_v6.py")
add_manual("LoraLR",           5e-5,  "5e-5",   "finetune_experiment_v6.py")
add_manual("LoraBatchSize",    4,     "4",      "finetune_experiment_v6.py")
add_manual("LoraEpochs",       5,     "5",      "finetune_experiment_v6.py")
add_manual("LoraWeightDecay",  0.01,  "0.01",   "finetune_experiment_v6.py")
add_manual("LoraMaxLength",    128,   "128",    "finetune_experiment_v6.py")
add_manual("LoraOptimizer",    "AdamW (HuggingFace default)", "AdamW (HuggingFace default)",
                                                  "finetune_experiment_v6.py")
add_manual("LoraHalfPrec",     "fp16", "fp16",   "finetune_experiment_v6.py")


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
    "% AUTO-GENERATED by src/legacy/generate_macros_v1.py — do not edit by hand.",
    "% Re-generate with: python3 src/legacy/generate_macros_v1.py",
    "% Source of truth: results/ssot.json",
    "",
]
for name in sorted(_macros.keys()):
    display = _macros[name]["display"]
    tex_lines.append(f"\\newcommand{{\\{name}}}{{{display}}}")

write_tex(ROOT / "latex/macros.tex", tex_lines)
print(f"\nTotal: {len(_macros)} macros")
