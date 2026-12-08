# Area Chair assessment (mock ARR panel, 2026-12-08)

Paper: "Parts, Definitions, or Usage? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read"
Read: built PDF (latex/build/main.pdf via pdftotext), latex/main.tex, latex/macros.tex, latex/table_*.tex,
notes/prereg_*.md, results/reviewer_information.json, results/reviewer_writing.json (via scripts/generate_macros_v2.py),
human_eval/usage_eval/ANALYSIS_PLAN.md. I did not read other panel files, key.csv or sample.json.
PDF line numbers are the ACL ruler numbers ("PDF l.NNN"); source cites are latex/main.tex:LINE (abstract and each
section are single long lines, so a source cite points to the whole paragraph).

## Summary of contribution

When a closed-vocabulary MT model (NLLB) maps a Chinese character to `<unk>`, the paper adds one trainable embedding
row per such character with everything else frozen, and then asks what evidence should train that row when the
character has no parallel data. It compares three kinds of evidence on the same frozen fix: parts (radicals,
components, glyphs), definitions (CC-CEDICT, as an initialization or as training pairs), and usage (ten LLM-written
example sentence pairs). The comparison is against a matched reference trained on every mined real pair (at most 50),
in two directions. The main contribution is the ordering usage > definitions > parts (about 0) for reading,
judged by two LLM judges, across eight NLLB model-split cells over two pre-registered runs (Table 2, PDF l.288-297).
Two further results go with it. In English-to-Chinese generation, embeddings built from parts, sound or definitions
are over-emitted at below 1% precision, while usage-trained rows reach real-data precision (Table 4). The reading
ordering also holds for new tokens in a frozen Qwen2.5 LLM, where generation fails for every trained row (Table 5).

The title and the "parts, definitions, or usage" framing state this contribution accurately. The abstract is
mostly accurate but leaves out the LLM writing failure and overstates the writing result (see concerns M3, M4).
The contribution is an empirical comparison of evidence types, not a new method. The repair itself (new rows,
frozen model) is standard (Artetxe et al. 2020; cited).

## What works

- **The question is clean and the design isolates it.** One training path is kept and only the evidence varies,
  against a matched full-data reference (main.tex:84-90, PDF l.168-197). The information-versus-mechanism experiment
  (Table 3) is the strongest part of the paper. Usage written without the dictionary does at least as well as with
  it (90/85% vs 85/78%), and definitions trained through the same path recover 46/39%. I checked these values against
  results/reviewer_information.json (pooled Qwen synth10 0.853, nodict10 0.902, def10 0.456, prior 0.544; Gemma
  0.783 / 0.851 / 0.395 / 0.488), and they match the table.
- **The paper reports where its pre-registration failed.** Both confirmation runs missed the pre-registered 80% bar,
  and the paper says so and claims "about three quarters" rather than a confirmed threshold (PDF l.314-317,
  main.tex:171). The LLM writing prediction that failed gets a subsection header saying so ("The writing prediction
  does not transfer", PDF l.460). The 10-versus-20 choice is labelled post hoc, and a fresh confirmation was run for
  it. Reviewers will notice this level of candour, and it builds credibility.
- **The writing test is the most original idea in the paper.** An initialization can help encoder-side reading while
  wrecking decoder-side generation: the dictionary prior recovers about half the reading gain but writes at 0.25-0.54%
  precision with 15k-45k spurious emissions (Table 4). "Judge a new embedding where the model must generate it" is a
  transferable lesson for the vocabulary-extension community, and practitioners can act on it.
- **Robustness work is thorough.** Two judges from different families, a character-clustered bootstrap with a
  connected-component sensitivity check (PDF l.811-822), a memorization check against test sentences (PDF l.330-338),
  equivalence bounds for the parts null result (Table 11), a coverage-matched reanalysis, and a second teacher.
- **Motivation is concrete.** 1,048 of the 3,500 most common characters map to `<unk>`, and 32% of standard test
  sentences are affected (§3). That is a real deployed-system gap.

## Main concerns

**C1 [major] The headline is a ratio of small absolute gains, and no main-text table gives absolute accuracy.**
Every zero-data result in Tables 2 and 3 is a recovered share. From results/reviewer_information.json, Qwen-judged
accuracy on the held-out sentences is 5-11% for the mean row and 12-20% for the full-data reference. The denominator
is therefore a 6-10 point gain, and the usage-versus-definitions gap is roughly 3-6 absolute points per cell (e.g.
NLLB-3.3B s1: usage 17.3%, definitions 14.2%, reference 19.9%). "Recovers about all of it" (abstract) means reaching
about 20% judged accuracy. CIs above 100% (Table 3: 69%-104%, 75%-108%, 86%-118%) show how noisy the ratio is.
Reviewers will ask for absolute rates and will ask why even full data yields only ~20%. Is that the judge's
all-marks-correct rule (PDF l.884-886), name-heavy targets, or real difficulty? The main text needs absolute rates
next to the shares (one extra column, or a small figure), plus a sentence on why the ceiling is low.

**C2 [major] The reading claim rests entirely on LLM judges, and the human evaluation is a placeholder.**
§10 is literally "[PENDING ...]" (PDF l.493-499, main.tex:161-163), and Appendix D has PENDING recruitment, consent
and compensation (PDF l.864-867). Without it, the paper's only evidence for usage > definitions is two LLM judges
that agree on significance but differ about 2x in accept rate (PDF l.207-210) and have κ 0.40-0.52 per item
(Table 9 caption). The pre-registered plan (human_eval/usage_eval/ANALYSIS_PLAN.md) is sound: 200 stratified items,
primary test usage minus definitions, reported whatever the outcome. Its dry run shows the primary contrast is
detectable only if humans agree with the judges (Qwen CI 0.14 to 1.43, very wide), and the secondary usage-versus-prior
contrast is underpowered. The plan covers only the Table 3 arms (mean, prior, def10, synth10, full50), not the
no-dictionary or Gemma-teacher arms that the abstract highlights.
How much the paper depends on it: for the reading claim, almost entirely. The writing claim (exact character
matching) and the parts null result do not depend on it. If humans confirm usage > definitions, the paper is a solid
Findings paper with a case for main. If humans do not confirm it, the reading story collapses to "LLM judges prefer
usage", and the paper is not ready. An ARR submission with an empty §10 would likely draw "incomplete" from at least
one reviewer. Either fill it before submission or remove the section and present the judges as the evaluation, with
their limits stated.

**C3 [major] The teacher and the primary judge are the same model, and this is not disclosed.**
Qwen2.5-32B-Instruct writes the usage examples (PDF l.292-296) and is also the primary judge (PDF l.201). The second
teacher (Gemma-4-31B) is judged partly by a Gemma-2 judge. Because the judge sees the reference, a direct
self-preference effect is limited. Correlated knowledge is still possible: where the teacher misreads a character
and the student learns that sense, the same model may be more lenient toward that rendering. The follow-up
pre-registration names this risk for Gemma (notes/prereg_followup_experiments.md, §b), but the paper does not
discuss it for Qwen. The cross-judge, cross-teacher agreement (usage beats definitions under every teacher-judge
combination) largely addresses this, so the fix is mainly to say so: one sentence in §4 or Limitations, plus a 2x2
teacher × judge summary.

**C4 [major] The abstract scopes the LLM transfer and the writing result too generously.**
(a) "The ordering carries over to new tokens added to a frozen decoder-only LLM" (main.tex:49) is true only for
reading. In the LLM, usage rows write at 3.3%-9.6% precision with chrF down 4-6 points (Table 5). By the paper's own
pre-registered criterion (precision < 10% or chrF drop > 1), usage breaks generation in every LLM cell, so the
pre-registered prediction (2) failed on both halves (notes/prereg_followup_experiments.md, lines 53-54). The intro
bullet and §8 say this; the abstract does not, and it should.
(b) "LLM-written examples produce them at 80%-85% precision, close to real data" omits that recall is 15%-20% against
28%-34%, about half (Table 4; PDF l.416-418). The conclusion says "write the character at real-data precision"
(main.tex:167), which is true but is a precision-only framing that reviewers will call selective.
(c) The writing usage arm is "20 LLM examples, prior start" (table_writing.tex:20), while the reading headline is
ten examples from the mean or prior start. The writing claim is therefore about a different usage arm than the one
headlined for reading. Either state this or run the ten-example arm. UNVERIFIED whether a ten-example writing run
exists.
(d) The abstract says "precision at most 0.5%", while Table 4 shows 0.25%-0.54% for the dictionary prior. The macro
rounds 0.54% to one decimal (scripts/generate_macros_v2.py:1714). Write "below 1%" or "at most 0.54%".

**C5 [major] The pre-registration statement is broader than the record.**
main.tex:92 says "Every zero-data experiment was pre-registered with its decision rule before it ran." The pre-reg
files date from 2026-10-20 (trained map) and 2026-12-05/07 (teacher pilot, confirmation, Cantonese, review and
follow-up experiments). The parts experiments (§6.1, 37 comparisons) and the dictionary-prior selection and
validation (§6.2) come from earlier work with no pre-registration file I could find; §6.2's "splits fixed in advance"
is a weaker claim. The sentence's own list ("the pilot, the confirmation, the writing test, ...") implicitly scopes it,
but as written a reviewer will read it as covering §6.1-6.2. Rewrite it as "The usage experiments, the writing test,
and the follow-ups were pre-registered ...". Pre-registration is one of the paper's selling points, so it must be
exact.

**C6 [major] The few-pair parts claim does not match the visible appendix table.**
§6.1 says "With one to twenty real pairs, structure priors gain at most 1.4 points (Appendix B)" (main.tex:107;
PDF l.270-271; macro \FSeedQwenMax = 1.4, macros.tex:7033, labelled as a 3-seed, 8-cell analysis). Appendix B does
not present that analysis. The single-seed Table 13 shows larger gains: radical on NLLB-600M at 2 pairs is
12.0% vs 9.6% (all) and 14.3%* vs 10.9% (words, marked significant), and predicted structure on NLLB-3.3B at 1 pair
is 17.1% vs 14.8%. I could not find the script that generates \FSeedQwenMax in scripts/ or src/ (UNVERIFIED
provenance). The sentence, the 3-seed table it rests on, and Table 13 need to be reconciled, with the seeded table
shown, or a reviewer will report a contradiction.

**C7 [major] The reference is weak, and its per-character data size is not reported.**
"Every real pair" means at most 50 mined WMT19 pairs per character (PDF l.175-177). How many held-out characters
have fewer than ten real pairs is not reported. If many do, "ten LLM examples recover 95%-101%" partly says ten clean
pairs beat fewer than ten noisy, name-heavy mined pairs, which is a different and weaker claim. UNVERIFIED: I found
no statistic for the reference's pair-count distribution. Report it, and ideally the share stratified by real-pair
count.

**C8 [minor] Significance and generality are narrow.**
All primary evidence is Chinese characters in NLLB (two sizes, held-out splits drawn from one test pool).
Generalization rests on (i) a forgetting simulation with Japanese and German, for definitions only (Table 6);
(ii) a 49-sentence Cantonese illustration, which the paper correctly calls not a test (PDF l.489-490); and
(iii) an artificial LLM setting in which known characters are replaced by fresh tokens and the model's native path
gains 1.7-2.0x the reference (PDF l.455-459). The Limitations section discloses most of this. A main-track reviewer
will still say the finding that "usage beats definitions" for embeddings is expected from distributional semantics,
and will look for the surprising part in the writing result, which is the paper's stronger novelty claim.

**C9 [minor] Related work misses the closest prior art on embeddings from a few contexts.**
À la carte embeddings (Khodak et al., ACL 2018), Herbelot & Baroni (2017) on high-risk learning from tiny data, and
HiCE (Hu et al., ACL 2019) all build embeddings for new words from a few usage contexts. They are the direct
precedent for "usage" and will be named by reviewers. Classic `<unk>`-replacement work for NMT (Luong et al. 2015;
Jean et al. 2015), zero-shot tokenizer transfer (Minixhofer et al. 2024), and Chinese vocabulary extension for LLMs
(e.g. Chinese-LLaMA) are also missing (main.tex:68-74).

**C10 [minor] §5 spends main-text space on the earlier remedies paper.**
Table 1 is a full-width 12-row table (PDF l.210-229) comparing LoRA, pinyin, gloss, variant and decomposition inputs
when data exists. It motivates "new embeddings are needed", but that could be one sentence and a 3-row table, with
the rest moved to the appendix. The space would hold the absolute-rate information (C1), the human evaluation (C2),
and a summary figure (S1).

**C11 [minor] Table 5 has internal problems.**
The caption defines "n/a = never emitted" but no cell uses it (table_llm.tex:17), even though the definition-start
row was emitted once and shows 0.0%. The caption says "Qwen2.5-1.5B" while the text says "Qwen2.5-1.5B-Instruct"
(main.tex:150). It is also worth stating that the Qwen-family teacher writes data for a Qwen-family student.

**S1 [style] The main text has no figure.**
Within 8 pages, the paper's core message is a two-dimensional contrast: reading share (x) against writing
precision or emissions (y), one point per evidence type, with real data and mean as anchors. Parts sit at (0, ~0%),
definitions at (~50%, <1%), usage at (~80%, ~80%). That figure would carry the paper's contribution better than any
table and would answer "is a figure needed": yes, this one. The only figure today (few-shot curve) sits in the
appendix and is numbered Figure 1 although only the appendix refers to it.

**S2 [style] The introduction is very short (one framing paragraph plus five bullets, PDF l.040-100).**
It never argues why the community should care beyond NLLB. The space freed in C10 could carry a short paragraph on
the general lesson for vocabulary extension (writing-side evaluation; usage as the teaching signal).

**S3 [style] Small consistency issues.**
The abstract orders "79% and 81%" as Gemma-then-Qwen while the body uses Qwen-then-Gemma ("81% and 79%",
PDF l.318-319). Table 3's caption renders "dagger" as a literal word (PDF l.357). Table 6's caption has a stray line
break (PDF l.711-712).

## Venue recommendation

**Findings, as the paper stands, conditional on the human evaluation being completed and supportive.
Not ready if submitted with §10 still PENDING.**

Reasons. The question is well posed, the experiments are careful and unusually honest about failed pre-registered
bars, and the writing-side finding is a useful lesson for anyone extending vocabularies. Against main-track
acceptance:
- The scope is one script, one MT family, and one LLM family in an artificial setting.
- The headline reading effect is a ratio over gains of 6-10 absolute points, judged only by LLMs, one of which is the
  teacher.
- The method contribution is nil (by design).
- The LLM extension partly contradicts the writing story it was meant to generalize.

Typical ARR scores for this profile are 3-3.5, which lands in Findings. A positive human evaluation, absolute numbers
in the main text, and a sharper writing-side framing (with the LLM failure up front, as a finding about where new
rows compete with native paths) could move it to 3.5-4 and a main-conference argument. Without the human
evaluation, I would expect at least one reviewer at 2.5 ("incomplete; judge-only evidence").

## The three changes that would most improve the paper's standing

1. **Complete the pre-registered human evaluation and put the result in §10, whatever it is.** Extend it, if
   feasible, to include the no-dictionary usage arm. This is the single largest determinant of the reading claim's
   credibility (C2, C3).
2. **Make the evidence legible and correctly scoped.** Add absolute judged accuracy next to every recovered share,
   with a sentence on the ~20% ceiling (C1). Report the real-pair count distribution of the reference (C7). Fix the
   abstract and conclusion scoping: LLM writing fails for every trained row; usage writes at about half the
   real-data recall; the writing arm is 20 examples; precision "below 1%" (C4). Reconcile the "at most 1.4 points"
   few-pair claim with Table 13 (C6). Narrow the "every zero-data experiment was pre-registered" sentence (C5).
3. **Restructure the 8 pages around the two-axis finding.** Compress §5 and Table 1 to a few lines. Add one main-text
   figure plotting reading share against writing precision per evidence type. Add the missing few-context embedding
   literature (à la carte, HiCE, Herbelot & Baroni) so the novelty claim sits on the writing-side result and the
   controlled comparison rather than on "usage helps" alone (C9, C10, S1).

## Scores

- **Overall: 3.0 / 5** (Findings). 3.5 if the human evaluation is in and supportive and changes 2-3 are made.
- **Confidence: 4 / 5.** I read the full paper, the pre-registrations and the key result files, and checked the
  Table 3 numbers against the JSON. I did not re-run any analysis, and the items marked UNVERIFIED above are open.
