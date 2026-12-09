# ARR Review: Reviewer 1 (MT, tokenization / vocabulary extension, Chinese NLP)

**Paper:** Parts, Definitions, or Usage? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read
**Track:** main, long paper

Line numbers are the PDF margin numbers in `latex/build/main.pdf`. `main.tex:N` refers to `latex/main.tex`. Where I checked a claim against `results/`, `scripts/` or `src/`, I say so.

---

## Paper summary

NLLB-200's SentencePiece vocabulary has single-character tokens for only 3,719 of 27,584 CJK characters, so 1,048 of the 3,500 tier-one General Standard characters become `<unk>`, and 32% of the pooled WMT20/21 + FLORES+ zh sentences contain one. (I recomputed this as 1,914 of 5,955 from `results/coverage_stats.json`.) The fix adds one embedding row per unreadable character (23,865 rows) and trains only those rows with the network frozen. With mined WMT19 pairs, this beats LoRA, pinyin/gloss substitution and decomposition (Table 1). The core of the paper is the zero-data case. Held-out characters, chosen among those that do have mined pairs, are stripped of all data. Three kinds of evidence are then compared: parts (radical/component/stroke/glyph priors), definitions (a CC-CEDICT entry encoded and ridge-mapped as an initialization, or trained on as char→sense pairs or "definitional sentences"), and usage (10–20 LLM-written example sentence pairs). The metric is the share of the gain of a reference trained on every mined pair (≤50 per character), judged by two LLM judges. The headline is a recipe: dictionary-prior start plus ten Qwen2.5-32B examples recovers 77%/77% of the reference gain on a pre-registered confirmation run. It misses the pre-registered 80% bar. The paper also reports these findings:
- Parts help with nothing (equivalence at ±3 points).
- Definitions recover about half, and only as an initialization.
- Usage wins even without the dictionary in the prompt, and a Gemma-4 teacher reaches 95–101% on pilot splits.
- Untrained non-mean rows wreck English→Chinese generation, while trained rows do not.
- In frozen LLMs, usage again reads best, but every trained new row is over-generated.
- A small Cantonese test mostly fails.
- Human evaluation is pending.

## Strengths

1. **A real, under-discussed problem, measured carefully.** The coverage audit (§3, lines 155–176) is useful and, as far as I can tell, new. Losing 1,048 tier-one characters in a model that is widely deployed for low-resource directions matters in practice. The frozen-row design keeps unaffected inputs byte-identical (lines 266–268), which is an attractive deployment property.
2. **Unusually disciplined experimental hygiene for this area.** The paper pre-registers decision rules (I read `notes/prereg_llm_teacher.md` and `notes/prereg_confirmation.md`, and they match the text). It reports the missed 80% bar honestly (lines 345–348) and separates descriptive from confirmatory analyses. It uses character-clustered bootstraps with a connected-component sensitivity check, two judges from different families, a leakage check (lines 359–372) and a re-judging reproducibility check (lines 446–448). The pre-registered writing prediction failed, and the authors narrowed the claim as their rule required (lines 485–491, `notes/prereg_followup_experiments.md:104–106`). That is good practice.
3. **The information/mechanism decomposition (§6.4, Table 3) is the paper's best experiment.** All arms share one training path, and the arms isolate dictionary-in-prompt, format, pinyin leakage, teacher identity and a monolingual FOCUS-style prior. As a result, "usage > definitions" is much more than a teacher-quality artifact.
4. **The writing analysis is a useful caution for the vocabulary-extension literature.** An initialization that helps the encoder read a token (the dictionary prior) can make the decoder emit that token tens of thousands of times (Table 4, upper block). Most embedding-initialization papers (WECHSEL, FOCUS, OFA-style) evaluate only understanding or perplexity. This is worth having on record, even if the mechanism is the one Hewitt (2021) already described.

## Weaknesses

**W1 (major): "Ten such examples are worth roughly five to ten real pairs" is not supported, and the paper's own numbers contradict it.** (Abstract 017–018; intro 082; lines 348–353; `main.tex:121`.)
- I traced the macros `\YRealFiveShare` and `\YRealTenShare` to `scripts/generate_macros_v2.py:1110–1115`. They are computed from `results/fewshot_judge.csv` on **split s1**, the split on which the dictionary prior was selected. The run is single-seed, mean-initialized, and covers different characters from the confirmation splits.
- Ten real pairs recover 63–76% there, and five recover 56–71%. The curve is non-monotone: on NLLB-3.3B, 5 pairs give 70% and 10 pairs give 63% (Table 14: 19.7% vs 18.9%).
- The ten-example recipe recovers 77% on confirmation and 86% on pilot. Taken at face value, ten LLM examples are worth **at least** ten real pairs, not "five to ten".
- The comparison is also unmatched on initialization. The recipe starts from the dictionary prior, which alone already recovers 54%, while the real-pair curve starts from the mean.
- A matched comparison would start real pairs from a definition prior. On Table 14's static-gloss+pinyin start, ten real pairs give (14.6−6.6)/(15.5−6.6) = 90% on 600M and (21.1−11.9)/(23.0−11.9) = 83% on 3.3B. That points to "slightly fewer than ten", but on a different prior and split.
- Either way, a single-seed, non-monotone, cross-split comparison cannot support an exchange rate in the abstract. Either run real-k-pair arms (k ∈ {2, 5, 10}, prior start, ≥3 seeds) on the confirmation splits, or drop the sentence.

**W2 (major): "the trained row is safe to generate" (abstract 018–019; intro 082–083) is stated for a configuration that was never tested in writing, under a writable set that leaks the test characters.**
- (a) The headline recipe is ten examples with a prior start. The writing experiments contain no such arm. I listed `results/into_zh/nllb-*/`: the arms are `synth` (twenty examples, prior start; Table 4 upper block) and `synth10_mean` / `gsynth10_mean` / `nodict10_mean` (ten examples, **mean** start; lower block). No `synth10_prior` run exists.
- This matters because the prior-start row is exactly the one that, untrained, emits 15k–45k times at 0.3–0.5% precision (`results/into_zh_summary.json`, `heldout_*/prior`). Whether ten updates are enough to tame it, rather than twenty, is the question the claim depends on.
- Writing was also tested only on pilot splits, not on the confirmation splits behind the 77%.
- (b) The writable set is "the new rows a run trained plus the held-out characters under test" (lines 235–237, 476–480). Choosing the writable set with knowledge of which characters appear in the test references is an oracle that a deployed system does not have.
- The one realistic configuration in the repo is the full fix on all affected sentences (`into_zh_summary.json`, `all_affected/full`). There, real-data rows write at **46% (600M) and 53% (3.3B) precision**, not the ~80% in Table 4 (the text reports these at lines 453–457 without making the contrast).
- So once many rows compete, even real-data rows produce about one false emission per correct one. The Limitations section (635–638) also says unaffected English→Chinese outputs were not checked.
- "Safe" should be replaced by a precise statement ("in a restricted writable set, trained usage rows write at real-data precision"). Alternatively, run the recipe with all 23,865 rows writable on the confirmation splits and report the effect on unaffected sentences.

**W3 (major): The "three quarters of the gain" framing hides how small the absolute effect is, and how little the LLM examples add over the no-LLM prior.**
- From `results/confirmation_decision.json` and `macros.tex:9386–9396` (confirmation, Qwen judge):
  - mean row: 9% judged correct
  - dictionary prior: 16%
  - ten examples: 19%
  - full-data reference: 22%
- Under Gemma the same figures are 20 / 29 / 33 / 37%.
- Thus the LLM-written examples, which are the paper's method, add about **3 absolute points (Qwen) or 4 (Gemma)** over a prior that needs no LLM. Even the full reference leaves about 78% of affected sentences judged wrong under Qwen.
- The "4 of 4 cells" claim is point estimates. In the NLLB-3.3B s4 cell, ten examples beat the prior by 22.4% vs 21.2% under Qwen (≈8 sentences) and by 0.60 vs 0.55 share under Gemma. No per-cell test is reported.
- There is also an internal inconsistency in how a 3-point effect is treated. For parts, a ±3-point equivalence margin (lines 282, 249–250; not pre-registered) is used to declare "nothing measurable" (abstract 022–023). On split s1 that margin is 27–34% of the full-data gain: Table 10 reference gains are 8.9 and 11.1 points. For usage, an effect of the same size is the headline.
- Either justify the margin relative to the reference gain or report parts with the same recovered-share metric and CI. The absolute numbers belong in the abstract next to the ratio.

**W4 (major): The contribution as framed is a recipe, but every ingredient is known and the strongest practical baselines are missing.**
- Frozen-model new-embedding training is Artetxe et al. (2020), and conceptually prompt tuning / textual inversion. Mean initialization to avoid over-generation is Hewitt (2021). LLM-written targeted data for a smaller MT model's weaknesses is MT-Patcher (Li et al., 2024).
- The novelty is the controlled comparison of evidence types. That is an analysis contribution, which is fine, but the abstract and intro now sell a method. A method paper needs to beat the alternatives a practitioner would actually use. None of the following, all zero-parallel-data alternatives available to someone who already runs Qwen2.5-32B, is compared:
- (a) **LLM source rewriting at inference.** Have the same teacher rewrite unreadable characters into a readable paraphrase or synonym, then translate with NLLB. Table 1's "gloss input" (English gloss spliced into Chinese) is a crude strawman of this.
- (b) **Pivoting.** Qwen zh→en, then NLLB en→X, for the low-resource-target scenario used to motivate keeping NLLB (lines 047–050, 269–273). Qwen2.5-7B zero-shot is already at 47.3% vs 23.9% for the full-data fix into English (Table 1).
- (c) **Script/variant normalization.** For Traditional and Cantonese input (29% affected, §3 lines 169–171), the obvious production fix is OpenCC t2s before NLLB. The repo uses OpenCC only to *create* Traditional training data (`notes/research_log.md:2129`), not as a baseline. The 13% of held-out characters with a known variant (line 928) should also be reported as a "map to variant" baseline in the zero-data tables.
- (d) **Lexicon pairs.** CC-CEDICT contains *multi-character word entries* for most characters (e.g. a bound morpheme appears in 琵琶 "pipa"). Training on (word → English gloss) pairs is the natural no-LLM "definitions as training pairs" arm. It would be much stronger than the char→sense arm, whose sources are bare single characters and whose ten pairs hold a median of 2 distinct senses (lines 386–390).
- Without (a)–(d), I cannot judge whether the recipe is the best thing to do for a character with no data. That is the claim a main-track method paper needs.

**W5 (major): Human evaluation and artifacts are placeholders.**
- §10 (lines 580–586) is a red `[PENDING]` block. Appendix D (lines 990–998) has `[PENDING: repository link]` and `[PENDING: annotator recruitment, proficiency, compensation, consent]`.
- Every reading result rests on LLM judges whose absolute rates differ by about 2× (lines 217–218; Gemma 20%→37% vs Qwen 9%→22%). Per-item agreement is κ 0.40–0.52 (Table 8 caption). The primary judge is also the primary teacher (Qwen2.5-32B).
- The second-teacher check (lines 316–319) addresses self-preference only under the Qwen judge. The Gemma-4 teacher (Gemma family) is then scored by a Gemma-2 judge, which reintroduces the same-family issue for the second judge.
- A recovered *share* built from two small differences of LLM-judge accept rates is fragile. CIs extend above 100% (Table 3: 67%–108%, 72%–112%, 83%–122%; Table 5: 74%–120%).
- I would not accept the paper's central contrast (usage minus definitions) without the planned human evaluation. As submitted, a section of the paper is missing.

**W6 (major): The evaluation characters are selected to be the easy case for an LLM teacher, while the motivating case fails.**
- Held-out characters are drawn from test-set unreadable characters *that have mined WMT19 pairs* (lines 188–191). By construction they are attested in a large news corpus, and so are very likely known to Qwen.
- The intro motivates the method with small corpora and "varieties such as Cantonese whose characters Mandarin data never covers" (lines 054–057). On the one real-variety test (§9, lines 562–579), the teacher writes usable examples for 14 of 27 characters. Only 1 of 4 model–judge cells is significant, and there "the prior does as well as the examples". The Chuvash test (Appendix E) also fails: the teacher writes usable examples for 4 of 7 forms, and no zero-data row beats `<unk>`.
- The method therefore works where the LLM already knows the character (common Mandarin characters, which a byte-fallback LLM could translate directly) and not where it is needed.
- The paper says this honestly in §9 and the Limitations. But the abstract and intro framing ("a recipe without parallel data") should be scoped to "characters the teacher LLM knows". Results stratified by character frequency (e.g. tier 1 vs tiers 2–3 of the General Standard table, or by WMT19 count) would show whether gains shrink for rarer characters.

**W7 (minor-to-major): The ten-versus-twenty reversal is unexplained and undercuts the mechanism story.**
- On confirmation, twenty examples recover 62% (Qwen) against 77% for ten (Table 2). In individual cells the gap is large: on NLLB-3.3B s3, 0.52 vs 0.91 (`confirmation_decision.json`).
- If "the usage itself teaches the row" (abstract 029–030), more usage should not hurt by 15 points. The pre-registered follow-up on the second ten examples (lines 354–358) left it unexplained.
- Training is a fixed 3 epochs over the joint set (`src/train_unk_embeddings.py`, `notes/prereg_llm_teacher.md`), so twenty examples also mean twice as many updates to the held-out rows. Over-fitting the row norm or drifting away from the prior is a candidate.
- Please report held-out row norms and cosine to the prior/reference row as a function of k. A learning-rate × k sweep on a dev split would also help. Until then, "ten" looks like a tuned hyperparameter selected post hoc on the pilot (`notes/prereg_confirmation.md`: "its best variants … were noticed after the fact"). The pilot→confirmation drop from 86% to 77% is consistent with winner's curse.

**W8 (minor): The "two pre-registered runs" wording overstates the confirmation of the ten-example arm.**
- Intro 080–081 says ten examples recover about three quarters "across two pre-registered runs". In the pilot, the pre-registered primary arm was *twenty* examples, and ten was noticed post hoc (line 331–333). Only one run pre-registered ten as primary.
- The confirmation splits share 227 of 443 characters with the pilot, "with the same greedy teacher examples" (lines 334–336), so the two runs are not independent.
- Table 2's "All 8 cells" column (81%/79%) pools the post-hoc-selected pilot with confirmation. It is labelled descriptive, but it is the most prominent number in the table. I would drop it or move it to the appendix.
- "77% and 77%" in the abstract (016) reads like two runs. It is two judges.

**W9 (minor): The definitions arm depends heavily on CC-CEDICT, which is a weak dictionary for single characters.**
- CC-CEDICT is word-oriented. Single-character entries for bound morphemes are often "surname X", "variant of Y", or "used in Z". The paper notes that the ten definition pairs have a median of 2 senses and that 32% repeat one sense ten times (lines 388–390). Some held-out characters have no entry at all (lines 399–401).
- "Definitions help about half, and only as an initialization" is therefore a claim about CC-CEDICT, not about definitions.
- A richer monolingual dictionary (Xinhua / 现代汉语词典 entries, or Wiktionary, which has example compounds), or the multi-character-word pairs in W4(d), would test the general claim.
- Related: the dictionary prior *hurts names* (Table 10: names 3.5% → 0.7% on 600M), and pinyin is added to rescue them. Names are 753 of the 1,833 targets in Table 1. Please break the usage results (Tables 2–3) down by name vs content word. Usage examples written around a surname character may teach meaning but not romanization, and heteronyms (多音字) complicate both.

**W10 (minor): The section on new tokens in an LLM (§8) is weakly motivated and partly self-defeating.**
- Lines 531–532: reading the character through its own byte-fallback tokens gains 1.7–2.0× the *reference* new row. In that setting, adding a token is strictly worse for reading and breaks generation in every cell, including the real-data reference (lines 537–541).
- The section shows that the evidence ranking transfers, but the practical recommendation would be "don't add the token". The section is listed as a headline finding (intro 100–106) and uses a page of the 8.
- I would shorten it to a paragraph and move the calibration experiments to the appendix.

**W11 (minor): The "untrained priors break writing" finding is expected given prior work and should be positioned as such.**
- Hewitt (2021), already cited for initialization at line 125, argues for mean initialization precisely because rows away from the mean can dominate the softmax.
- The pre-registered follow-up then showed that *any* training removes the breakage (0 of 24 cells; lines 489–491). The intro bullet "Untrained priors break writing" (094–099) is thus mostly a statement about swapping untrained, non-mean rows into a tied output layer.
- Position it as confirming Hewitt in an MT setting with a quantitative scale, not as a new finding.

**W12 (minor): Presentation.**
- The prose is extremely number-dense. Many ranges never say what they range over: "39%–46%", "58%–63%" and "95%–101%" in the abstract are ranges over judges, and other ranges span cells or splits. Many sentences carry four or more statistics. A reader cannot tell which numbers are pre-registered without the asterisk system in the tables.
- Table 5's caption mentions "n/a = never emitted", but no cell uses n/a.
- The abstract's "15% of these characters never occur" (007–008) grammatically refers to the 1,048 tier-one characters. It is actually computed over test-set unreadable characters (lines 174–175; macro `\PFZeroHundredK`).
- "Every real pair" should say "up to 50 mined pairs" wherever it appears as the ceiling (abstract 013, Table 2). That is a modest reference, and "full-data" overstates it.
- The Gemma-4 citation (arXiv:2607.02770) and the claim that it is "stronger" need a sentence on what makes it stronger, since the paper's conclusion (line 597–598) leans on it.
- Table 3's Gemma-4 arm is pilot-only. "All of the gain with a stronger teacher" (conclusion 597–598; abstract 028–029) is a pilot-split, post-hoc-family result. Given the 86%→77% pilot→confirmation shrinkage of the Qwen arm, it should be hedged.

## Missing related work

- **Gal et al., "An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion", ICLR 2023.** This is the closest analog to "one new embedding row, model frozen, a handful of examples". The paper should situate its recipe relative to it.
- **Lester, Al-Rfou, Constant, "The Power of Scale for Parameter-Efficient Prompt Tuning", EMNLP 2021.** Also trains new embedding vectors with the model frozen.
- **Wang, Cho, Gu, "Neural Machine Translation with Byte-Level Subwords", AAAI 2020.** Byte-level BPE motivated exactly by CJK character coverage.
- **Xue et al., "ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models", TACL 2022** and **Clark et al., "CANINE", TACL 2022.** Token-free alternatives that remove the coverage gap.
- **Sennrich, Haddow, Birch, "Neural Machine Translation of Rare Words with Subword Units", ACL 2016** and **Luong et al., "Addressing the Rare Word Problem in Neural Machine Translation", ACL 2015.** Classic OOV handling in NMT. The latter is a copy/post-hoc dictionary approach, relevant to the substitution baselines.
- **Rust et al., "How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models", ACL 2021.** Tokenizer coverage as a bottleneck.
- **Pinter, Guthrie, Eisenstein, "Mimicking Word Embeddings using Subword RNNs", EMNLP 2017.** The canonical "parts" prior for OOV embeddings.
- **Schick & Schütze, "Attentive Mimicking: Better Word Embeddings by Attending to Informative Contexts", NAACL 2019.** Context-based (usage) OOV embeddings, a precursor to BERTRAM, which is cited.
- **Meng et al., "Glyce: Glyph-vectors for Chinese Character Representations", NeurIPS 2019** and **Sun et al., "ChineseBERT: Chinese Pretraining Enhanced by Glyph and Pinyin Information", ACL 2021.** Glyph and pinyin as character evidence in pretrained Chinese models, directly relevant to the parts and sound arms.
- **Minixhofer, Ponti, Vulić, "Zero-Shot Tokenizer Transfer", NeurIPS 2024** and **Liu et al., "OFA: A Framework of Initializing Unseen Subword Embeddings for Efficient Large-scale Multilingual Continued Pretraining", Findings of NAACL 2024.** Current embedding-initialization methods beyond WECHSEL/FOCUS.
- **Cui, Yang, Yao, "Efficient and Effective Text Encoding for Chinese LLaMA and Alpaca", arXiv 2023.** Chinese vocabulary extension of an LLM, relevant to §8.

## Questions for authors

1. Can you run the headline recipe (ten examples, prior start) in the writing test on the confirmation splits with **all** new rows writable? Please report precision, emissions and chrF on both affected and unaffected English→Chinese sentences.
2. What is the real-pair exchange rate on the confirmation splits with matched initialization (prior start, k ∈ {2, 5, 10}, ≥3 seeds)?
3. How does the recipe compare with (a) LLM source rewriting into readable characters, (b) LLM zh→en pivoting, (c) OpenCC/variant normalization, and (d) CC-CEDICT multi-character word pairs? All four are available without parallel data.
4. What explains ten > twenty? Please report row norms, cosine to the reference row, and results with a fixed number of updates per row.
5. Please break down Tables 2–3 by name vs content-word targets and by character frequency tier.
6. When will the human evaluation be completed? Is the primary test (usage minus definitions) powered at the planned sample size?
7. Why is the parts equivalence margin ±3 absolute points rather than a fraction of the reference gain? Is it pre-registered anywhere (lines 249–250 say no)?
8. What fraction of the 1,048 missing tier-one characters are Traditional/variant forms vs Simplified characters that are genuinely absent? Are any of them recoverable by Unicode/NFKC normalization (e.g. CJK compatibility ideographs)?

## Scores

- **Soundness: 3 / 5.** The core comparisons (usage > definitions-as-pairs, parts ≈ null within the stated margin, untrained non-mean rows break decoding) are well supported and unusually well controlled. However, three of the abstract's headline method claims outrun the evidence: the "five to ten real pairs" rate (W1), "safe to generate" (W2), and the framing that hides a 3–4-point absolute increment over the no-LLM prior (W3). The human evaluation that would anchor the LLM-judge ratios is missing.
- **Excitement: 2.5 / 5.** The coverage gap is a real and useful observation, and the evidence-type comparison is informative for vocabulary-extension work. The recipe itself combines known components (frozen new embeddings + LLM-written data). It helps mainly where the teacher already knows the character, fails on Cantonese and Chuvash, and is not compared with the obvious practical alternatives.
- **Overall assessment: 2.5 / 5 (borderline Findings; not main track as submitted).** The new method-first framing does **not** lift the paper to main-track level. The method claims are the least well-supported part of the paper, while the analysis is the best part. If the human evaluation is completed, W1–W3 are corrected or backed by the experiments above, and the paper is reframed as a controlled study of evidence for new-token embeddings, I would support Findings (3). A main-conference case would need (i) the deployment-realistic writing test, (ii) wins over the rewriting/pivot/normalization baselines, and (iii) evidence on characters the teacher does not already know well.
- **Confidence: 4 / 5.** I checked the key numbers against `results/confirmation_decision.json`, `results/into_zh_summary.json`, `results/coverage_stats.json`, `scripts/generate_macros_v2.py`, `src/train_unk_embeddings.py` and the pre-registrations. I did not re-run any model.
