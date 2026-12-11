# Mock ARR panel 4 triage (2026-12-10, commit f730cd4: analysis-first framing, seeds, rewrite baseline in)

Scores: domain 3 (soundness 3.5, excitement 3, conf 4); methods 3 (soundness 3.5, excitement 3, conf 4); AC 3.0
(conf 4, "3.5 and credible main track" with human eval + claim fixes). Panel 3 was 2.5 / 3 / 3.
All three: Findings as it stands. No number found wrong; methods reproduced every headline number from raw judge items
with its own code (seed-averaged shares, seed-aware CIs, rewrite shares and contrasts, names/other split).

"Verified" = checked by me against code/data on 2026-12-10.

## Claims that must change (verified)
Status 2026-12-10 late: all rows below applied in the paper except the "use" scope in abstract/intro/conclusion
(waits for prereg w; Limitations already scoped). Fresh-character and seen/new-word analyses in sec:usage.
| issue | raised by | verified | fix | effort |
|---|---|---|---|---|
| "Ten examples are worth five to ten real pairs" compares a mean-start real-pair curve (split s1, single seed, Qwen) with prior-start examples on the confirmation splits. From a prior start, ONE real pair already gives 78% (600M and 3.3B; results/fewshot_judge.csv, static-gloss+pinyin prior) | methods (W3), AC, domain | yes (recomputed: prior start 1 pair 78/78%, 2 pairs 90/83%; mean start 5 pairs 56/71%, 10 pairs 76/63%) | drop the exchange rate from intro and sec:usage; state the matched-start fact instead (descriptive): from the dictionary prior, ten examples do about as well as one real pair, and from the mean row about as well as ten | S |
| Form equivalence margin stated as 18-23% of the CONFIRMATION reference gain; the tests ran on s1 + pilot cells under Qwen, where the gain is 8.7-11.1 points, so the margin is 27-35% | methods (W4) | yes (YMarginRefShare = SBMargin / YAbsConfGain, generator l.1964) | compute the share over the tested cells; "bound near zero" -> "rule out effects larger than about a third of the reference gain" | S |
| Lead of examples over the prior rests partly on 227/443 characters reused from the pilot. Fresh characters only: examples 71/76% (seed 0) or 69/74% (seed-avg), prior 57/62%, lead ~11-14 points, CI includes 0 (methods' clustered bootstrap) | methods (W1) | yes for seed 0 (my code: fresh 1,302 sentences, Qwen 57 vs 71%, Gemma 62 vs 76%) | report the fresh-character analysis (descriptive) in sec:usage + Limitations; the three-quarters share holds on fresh characters, the lead over the prior is not established there | S (+ optional M run, below) |
| "Definitions recover about half": as training pairs they give 37-46% (seed-avg pilot 43/37%, Table info 46/39%), definitional sentences 58-63%, prior 49-54% | AC, domain | yes | "between about two fifths and three fifths of the gain" or name the conditions | S |
| Abstract: "76% and 77% in a pre-registered run" without saying the 80% bar was missed; the seeds prereg band was set knowing seed 0 = 77% | methods (W6c), AC | yes | abstract: "a pre-registered estimate; the run missed its 80% bar" | S |
| Rewrite names/other split stated in abstract/intro without the descriptive label or CIs | methods (W6d) | yes | add label; compute clustered CIs in recipe_analyze (methods got recipe-minus-rewrite names Q -7.2 [-14.6,-0.5], G -31.2; other Q +8.0 [5.3,10.6], G +4.1 [0.9,7.4]) | S |
| "Agree on significance in 65 of 68 comparisons" is over older remedy/prior tests, 33 null under both; per-item kappa on headline cells 0.47-0.54, 90% of disagreements are Gemma-yes/Qwen-no | methods (W2) | partly (judge_compare.csv scope yes; kappa not recomputed yet) | report kappa on headline cells; scope the 65/68 sentence | S |
| Seed-aware CI draws ONE seed per (cell, run), so it is an interval for a single run, not for the 3-seed mean (conservative) | methods (W5) | yes (seeds_analyze.seed_aware) | reword "CIs over seeds and characters" -> "intervals for a single training run (seed and character resampling)"; per-seed table in appendix; GPU-type note (A100 vs H100 bf16 differences) | S |
| "In the pilot twenty examples recover 80%" next to "missed the 80% bar": value is 79.99% | methods (W6b) | not yet | print one decimal or "just under" | S |
| Table usage (Table 1) single-seed next to seed-averaged text | methods (W6a), AC | yes | add seed-averaged rows | S |
| "The dictionary in the prompt adds nothing", "brings no further gain": nulls without contrast CIs | methods (W7) | yes | "no detectable effect" | S |
| Split naming off by one between paper (s1..s5) and preregs/code (_s1.._s4) | methods (W6e) | yes | mapping in appendix | S |
| Reference (<= 50 pairs, frozen) is not a ceiling: Gemma-4 examples reach 101% | domain, methods (W9) | yes | one sentence where recovered share is defined | S |
| Multiplicity across ~12 pre-registered follow-ups | methods (W8) | — | one paragraph: which headline claims survive Holm over the headline family (examples vs definitions does; examples vs prior marginal) | S |
| Scope: no-data is simulated on frequent characters that have WMT19 pairs and that the teacher knows; Cantonese/Chuvash show examples fail when the teacher does not know the character | domain (W1) | yes | scope "use does the work" in intro + Limitations to characters the teacher knows | S |

## Framing (AC; I can apply under Isaac's framing delegation)
- Meet "use is just synthetic parallel data" head-on: lead the use argument with examples vs definitional sentences
  (same LLM, same input, 20-22 points apart) and present the teacher effect (Qwen 76% vs Gemma-4 95-101%) as a finding.

## Needs Isaac
1. Human evaluation (all three; AC: never submit the PENDING placeholder; drop sec:human and say so if it cannot be done
   in time). Methods asks for per-category (names/other) agreement and headline contrasts under human labels.
2. Optional new run (W1): a pre-registered confirmation on a held-out character set disjoint from every earlier split
   (new split, zero-data training, teacher examples, prior, synth10_prior, reference, both judges; ~1 day of GPU).
   Would settle whether examples beat the prior out of sample. Recommend: yes, if the human eval is under way.
3. Optional (W3): matched-start real-pair curve with seeds on the confirmation splits, to state an exchange rate at all.
   Recommend: no; dropping the claim is enough.
