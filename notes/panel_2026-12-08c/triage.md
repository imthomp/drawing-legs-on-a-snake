# Mock ARR panel 3 triage (2026-12-08, after the method-first reframe of the abstract/intro, commit 5e7caf1)

Scores: domain 2.5 (soundness 3, excitement 2.5, conf 4); methods 3 (soundness 3, excitement 3, conf 4); AC 3 (conf 3.5).
All three: Findings, not main as it stands. Panel 2: 2.5 / 3 / 3. Methods reproduced Table 2, Table 5 reading shares and
every calibration number from raw judge items with its own code; pre-registration order verified from git timestamps.
Consensus: the method-first framing puts the weakest claims in front; the controlled comparison and the read/write
finding are the contribution.

"Verified" = checked by me against code/data on 2026-12-08.

## Fixed already (05c2617 and next commit)
| issue | raised by | verified | fix |
|---|---|---|---|
| Conclusion ran 3 lines onto p9 (reportkit's tolerance let it pass) | methods, AC | yes | trimmed; Conclusion ends on p8 |
| Limitations said "we did not try ordinary text" after g2 did; "Its follow-up without pinyin" dangling | methods, AC | yes | rewritten |
| "averaged over 3 seeds" also applied to Gemma, which has 2 (FSeedGemmaSeeds) | methods | yes | Gemma seed count stated |
| Conclusion "all of it with a stronger teacher" rests on pilot splits only | AC | yes | removed from Conclusion (abstract still has it, see below) |

## Open: needs Isaac (framing)
| issue | raised by | verified | proposed fix | effort |
|---|---|---|---|---|
| "Worth five to ten real pairs" in abstract/intro: single-seed, non-monotone real-pair curve (600M 56/76/63% at 5/10/20), on the prior-selection split, mean start, no CIs; ten LLM examples (77-86%) match or beat ten real pairs | all 3 | partly (it is labelled descriptive in the body; curve values from reviewers) | drop from abstract and intro; keep the descriptive body sentence | S |
| "Safe to generate" for the recipe row: no writing run of the actual recipe (prior start, 10 examples); Table 4 has prior+20 or mean+10 | all 3 | yes (prereg e, results/into_zh) | either reword to "rows trained on usage are safe to generate" or pre-register one writing run of prior+synth10 (4 NLLB cells, ~4 GPU-h) | S / M |
| Abstract "77% and 77% in a pre-registered confirmation run" hides that the run missed its 80% bar; intro "across two pre-registered runs" overstates (ten was post hoc in the pilot) | AC, domain, methods | yes | say "in a pre-registered confirmation run, which narrowly missed its bar"; intro "in the confirmation run" | S |
| Framing choice: method-first vs analysis-first (title is analysis-first) | all 3 | — | recommend: revert to analysis-first abstract with the recipe as one hedged takeaway sentence | S |
| Abstract length ~260-345 words, ~20 numbers; "77% and 77%" reads like a typo | AC | yes | cut to ~200 words | S |
| "flood the output (5 of 6 rows from parts, sound, or definitions)": the sound (pinyin) row is the one never emitted | AC | yes | name pinyin as the silent one | S |
| LLM section: abstract ends on a negative; calibration paragraph long; AC suggests one paragraph + appendix | AC, methods | — | move calibration detail to an appendix, keep two sentences in sec:llm; drop "reduces" from abstract or add the recall cost | S |
| "Every trained row breaks generation in all 6 cells, the reference included": in g's retrain the reference does not break in qwen2.5-1.5b_s1 (chrF drop 0.94, precision 14.8%); stored-run drop 1.03 is a coin flip under paired bootstrap | methods | yes (llm_newtok_calib.json real50_raw) | say "in 5-6 of 6 cells across two training runs" or report chrF drops with CIs | S |
| Absolute gains small: confirmation Qwen mean 9%, prior 16%, ten examples 19%, reference 22%; usage beats the prior by ~3-4 points, the size the paper calls "nothing" for parts | domain, methods | yes (YAbsConf*) | state absolute gap of usage over prior next to the ratio; discuss the margin consistently | S |

## Open: experiments (need Isaac's go)
| issue | raised by | proposed | cost |
|---|---|---|---|
| Single seed for every arm; ten-beats-twenty (62% vs 77%) unexplained | all 3 | 2 more seeds for synth10/synth20/prior/def10 on confirmation splits; or steps-matched 20 arm | L (~days GPU) |
| Recipe row writing test (see above) | all 3 | prior+synth10 into Chinese, 4 cells, pre-registered | M |
| Teacher knowledge vs usage as the cause (nodict >= dict, stronger teacher better, Cantonese null) | AC | report coverage-matched usage - defsent gap; argue in text | S |
| Practical baselines: LLM source rewriting at inference, Qwen pivot, OpenCC normalization, CC-CEDICT multi-char words as pairs | domain | out of scope argument in Limitations, or one inference baseline | S / M |

## Open: minor
- Connected-component clustering check degenerate (one component 57% of a cell); report as such (methods).
- No multiplicity correction across follow-up readings (methods): say readings are separate pre-registered decisions.
- 227/443 confirmation characters shared with the pilot: already stated in body; abstract should not imply independence.
- Related work candidates (domain/AC; verify via Crossref before adding): ZeTT, OFA, Textual Inversion, prompt tuning,
  ByT5/CANINE, Glyce/ChineseBERT, Chinese-LLaMA vocabulary extension, dictionary-at-inference MT.
- CJK glyphs blank in poppler text extraction (AC): check the PDF renders them in two viewers (fonts embedded?).
- Human evaluation + code URL + Appendix D still PENDING (Isaac).
