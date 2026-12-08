# ARR-Style Skeptical Area-Chair Review

**Title:** Parts, Definitions, or Usage? What a Pretrained Translation Model Needs to Learn a Character It Cannot Read

## Summary

The paper proposes adding one trainable embedding row for each Chinese character that a frozen closed-vocabulary MT model currently maps to `<unk>`. It compares radical/component priors, dictionary-derived priors, and ten or twenty LLM-written sentence pairs on held-out characters, and also evaluates English→Chinese generation. The central positive result is that, for two NLLB sizes and two LLM judges, ten usage examples recover roughly three quarters of the real-data reading gain, while definitions help mainly when used as initialization and parts provide little or no help. The writing result is stronger in the narrow tested setting: low-information rows overgenerate or undergenerate characters, whereas usage-trained rows emit them with 80–85% precision.

This is a clean, plausible Findings-level contribution, but “general method for teaching unread characters” is much larger than the evidence. The experiments use one teacher model (Qwen), two sizes of one model family (NLLB), mainly Chinese→English reading in the pre-registered core, and a very small Cantonese illustration. On the present evidence I would classify it as **solid Findings, not main track**.

## Strengths

- The frozen-row repair and held-out-character design are relevant and fairly rigorous: unknown characters with real pairs are held out, and the reference is the same rows trained on every real pair (`latex/main.tex:80-92`; `latex/table_usage.tex:1-20`). The 30% split and 258-character held-out set are visible in the setup and macros (`latex/main.tex:84-88`; `latex/macros.tex:3026-3054`).
- The information/mechanism experiment is useful. It changes prompt and training form while holding the target row and training size fixed, and shows that no-dictionary usage does at least as well as dictionary-prompt usage, while definition pairs are substantially worse (`latex/main.tex:136-142`; `latex/table_info.tex:1-20`; `latex/macros.tex:9185-9187,9193`).
- The writing diagnosis is a genuine extra contribution rather than an untested side claim: all but one of seven prior families are low precision or silent, while usage and real pairs emit held-out characters much more appropriately (`latex/table_writing.tex:1-23`; `latex/main.tex:133-143`; `latex/macros.tex:9201-9212`).
- The paper is candid about the pre-registered threshold not being met and that the all-eight-cells pooled estimate is descriptive (`latex/main.tex:123-126`; `notes/prereg_confirmation.md:17-19`).
- Code/result plumbing is consistent: the usage table is generated from the single SSOT and reports 10 and 20 arms, and the decision code explicitly pools gains and applies the stated bars (`latex/README.md:1-14`; `src/pilot_decision.py:1-32`; `latex/macros.tex:9220-9245,9258-9263`).

## Weaknesses

### [fatal] Framing exceeds verified scope

The abstract and conclusion state a general answer—“usage teaches,” “definitions only help reading,” “only usage can be written”—but the core data are a single teacher and single model family. The teacher is Qwen2.5-32B and is used in only one prompt family; the target models are NLLB-600M and NLLB-3.3B, and the judges are Qwen/Gemma (`latex/main.tex:39-43,65-73,86-92`; `latex/macros.tex:9213-9217`). This supports a Chinese/NLLB finding, not a result about pretrained MT generally. “Usage” may also be partially teacher knowledge or prompt-specific synthetic distribution, and the no-dictionary arm is only one teacher variant. The limitation explicitly recognizes this (`latex/main.tex:157-161`). **UNVERIFIED**: whether the ordering transfers to other closed-vocabulary architectures, scripts, languages, or LLM teachers.

### [major] 20 examples are worse than 10, and the explanation is underdetermined

The verified numbers show the unexpected reversal: in the pilot, 10 examples recover 86/82% versus 20 at 80/75% (Qwen/Gemma); confirmation gives 77/77% versus 62/72%, and the all-eight pooled values are 81/79% versus 69/73% (`latex/table_usage.tex:7-16`; `latex/macros.tex:9220-9225,9230-9235,9258-9263`). This is not a minor numerical wrinkle: it undermines a simple “more usage data” mechanism and matters for training guidance. The paper calls it an “observed after the fact” 10-vs-20 comparison and offers no validated reason—saturation, noisy second ten, overtraining, or distribution mismatch—beyond asserting not to use 20 (`latex/main.tex:120-126`; `notes/prereg_confirmation.md:11-18`). Why would later examples hurt, especially when the first ten are deliberately a prefix? An authors’ comparison with 5/10/15/20, rejection/quality-control checks, or a learning-curve would be needed.

### [major] “Parts do not help” is locally supported but too absolute

The null evidence is scoped to pretrained NLLB/opus-style and selected radical/component representations, with equivalence at ±3 points and 1–20-pair few-shot bounds (`latex/main.tex:100-118`; `latex/table_zs.tex:1-22`; `latex/macros.tex:9185-9212`). This is useful negative evidence, but it does not rule out a substantially better structure prior, a different componentization, or training-from-scratch effects. The paper also says structure is decodable from states but inconclusive about causal use (`latex/main.tex:164-176`). “Drawing legs on a snake” is therefore too strong for an abstraction over all parts priors. The conclusion should use “the particular structure priors tested did not improve these pretrained models.”

### [major] The definition-versus-usage contrast has coverage and form confounds

The definition arm covers only 228–237 of 258 characters per split, versus 249–251 usage characters, and bare-character→sense pairs differ qualitatively from sentence pairs (`latex/main.tex:136-142`; `latex/macros.tex:9314-9317`). Matching 83% of sentences is an added descriptive analysis, not a complete isolation (`latex/macros.tex:9193,9200`; `latex/table_info.tex:7-20`). Thus “usage, not dictionary information” is valid under the stated implementation, but it is not a pure causal contrast between semantic content and sentence form. The no-dictionary arm also gives the usage/LLM arm 440 characters, but only matching coverage is reported descriptively (`latex/macros.tex:9318`; `latex/main.tex:136-142`).

### [major] Cantonese evidence is too small and teacher-dependent to support the generalization

The Cantonese case has only 49 sentences and 27 zero-data characters, of which the teacher produced usable material for 14 (`latex/main.tex:144-147`; `latex/macros.tex:9276-9307`). On NLLB-3.3B, Gemma changes 22→37% for prior and 22→35% for examples, with only the former p=0.016 and the latter p=0.037; Qwen is at 2–6% and is not significant in any reported comparison. This is explicitly an illustration, not a test, and the paper is correct to say that, yet the abstract/title plural framing may leave readers with a broader impression. **UNVERIFIED**: Cantonese transfer beyond these 49 sentences and 14 teacher-covered characters.

### [major] Writing test mixes strong precision with weak recall and has a narrow target set

Usage rows recall 15–20% of reference occurrences at 80–85% precision, versus 28–34% recall and 76–81% precision for real data (`latex/table_writing.tex:7-21`; `latex/main.tex:133-143`; `latex/macros.tex:9208-9212`). Calling usage “real-data precision” is accurate, but recall remains half or less. It is not evidence that this is a general writing solution. The held-out target set is 1,914 sentences and 3,399 reference occurrences for the full-data reading, and ranges over only two sizes and two splits (`latex/macros.tex:9265-9275`). No unaffected-output guarantees are tested for writable sets.

### [major] Statistical evidence should not be described as “confirmed” in the pre-registered sense

Both pilot and confirmation missed at least one stated bar: the pilot was partial at Qwen 79.99% vs the 80% threshold, and confirmation gave 77/77% versus bars of 80/70 and did not confirm despite beating prior in all 4 Qwen cells (`latex/main.tex:120-126`; `latex/macros.tex:9240-9245`; `notes/prereg_confirmation.md:3-18`; `src/pilot_decision.py:26-38`). The 81/79 pooled all-eight result is non-pre-registered and descriptive (`latex/table_usage.tex:1-20`). Strong language such as “usage recovers about three quarters” is a defensible estimate, not pre-registered confirmation of the threshold.

### [minor] Main-track vs Findings suitability

For a Findings submission, the compact negative/diagnostic finding is appropriately sized. It is not a main-track story on the present evidence: one teacher, one model family, and no out-of-family transfer. Internal notes and prior review records themselves characterize it this way, though they are not a publication result (`notes/HANDOFF.md:220-235`; `notes/HANDOFF.md:189-194`; `reviews/v4/r10_area_chair.md:66-69`). The title and abstract already move toward a broad claim, while §6/§7 deliver narrower model-specific evidence.

### [minor] Abstract/introduction promise more than sections 6–7 deliver

The abstract promises a general reading-and-writing answer and mentions Cantonese in passing; the introduction promises direct comparisons and conclusions for both directions (`latex/main.tex:43-64`). §6 reports a 49-sentence illustration and §7 reports one pre-registered writing experiment in the two NLLB sizes, not independent generalization. The core §§3–5 establish coverage and NLLB reading. The Cantonese section is explicitly illustrative; it should not be used to support the headline. Likewise, “usage is the only” evidence is verified only across the listed parts/sound/definition families (`latex/main.tex:133-143`; `latex/table_writing.tex:7-21`).

### [minor] 20-LLM-example protocol is not enough to explain degradation

The 20-arm comparison was pre-registered for the pilot and held over in confirmation, but is not post-hoc piloted because the 10 arm was only noticed in the pilot. Confirmation was a fresh character set but not disjoint: it says splits overlap the pilot partly (`notes/prereg_confirmation.md:3-15`). That is appropriate for replication of a rule but cannot separate character difficulty from the 10-versus-20 intervention. A 5/10/15/20 curve and item-level quality analysis would turn the observed reversal into evidence rather than a warning.

### [style] Page budget and figure clarity

The main text from §§1–7 is roughly 5.3 of the eight allowed pages, with the Limitations section excluded from ARR page limits. Appendix starts at `latex/main.tex:163`, and Limitations is before it at `latex/main.tex:157-161`. Thus length is not a fatal issue. The main body is tables-heavy: `table_remedies`, `table_usage`, `table_info`, and `table_writing` provide most direct evidence, while the main text has no central narrative figure until the few-shot and erasure figures in appendices (`latex/main.tex:93-143,164-231`). A simple route-and-result overview or recovered-share plot in the main text would make the reading-writing split much clearer, but removing dense text or appendix tables is not necessary. The 8-page limit is met structurally; Limitations and appendices do not count as main text in the stated ARR convention.

### [minor] Clarity/style

The paper is generally precise and has a strong conceptual throughline, but macro-heavy citations and multiple descriptive add-ons complicate reading. “Pre-registered” appears several times and the all-eight/coverage-matched analyses are well-labeled, but readers must cross-reference numerous tables in the appendix. More of the core four-arm result and writing failure mode should be visible in a main-text figure rather than only in four tables. The idiom in the title is memorable but the scientific title and abstract overstate the scope.

## Questions for the Authors

1. Can you report the 5/10/15/20 learning curve, character-level pair quality, and a preregistered explanation or diagnostic for why 20 examples are worse than 10?
2. Can you reproduce the 10-example result with at least one different teacher model or a smaller teacher, and one non-NLLB target, such as a byte-BPE MT model?
3. Is “parts do not help” intended only for the listed priors on pretrained NLLB/opus models, or do you claim it for subcharacter structure more generally?
4. Can you provide coverage-matched and sentence-form-matched definition-versus-usage results as the primary information-mechanism table rather than descriptive addenda?
5. Does the writing result hold outside the 258 held-out characters and when the writable set is allowed to include characters not in the references, and can unaffected English→Chinese outputs remain unchanged?

## Score

**Overall: 3/5.** The verified negative, zero-data, and writing findings are coherent and useful, and the usage-vs-definition comparison is supported by pre-registered tables and two judges. The score is held back by broad scope claims, the 10-versus-20 reversal, and the lack of teacher/model transfer. This remains Findings-appropriate rather than clearly main track.

**Reviewer confidence: 4/5.** I checked the paper’s main and appendix structure, generated macros/tables, preregistration notes, and local result summaries. I did not run jobs or edit the paper/code/data.
