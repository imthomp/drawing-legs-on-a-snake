# Pre-registration: Cantonese characters with no parallel data (written 2026-12-05, before any Cantonese run)

**Setting (a real zero-data case, not simulated).** The Traditional-script fix (`results/unk_hant/<model>/mean_cjk_newrows.pt`,
frozen NLLB, new rows trained on WMT19 Mandarin converted to Traditional with OpenCC s2tw) has no training pair for 27
characters that NLLB cannot read and that occur in Cantonese FLORES+ (dev+devtest) but not in Taiwanese-Mandarin FLORES+:
`㤿冚凑唙喐嗮噏噚囄囓孥孭憸抆揈揸摼撠攰樖欬燶葱蜎踭鯭鼆`. Their rows sit at the mean initialization. 49 of 2,009 Cantonese
FLORES+ sentences contain at least one of them (揸 and 孥 account for 19 of the occurrences).

**Conditions (only the 27 rows differ; every other row and parameter is the existing fix):**
1. `mean` (status quo): the rows as trained, i.e. the mean initialization.
2. `prior`: the paper's recommended prior (dictionary entry read by the model's encoder, ridge-mapped into the embedding
   space with the map fit on known characters exactly as in zs_rich_priors, plus the romanization vector at weight 1:2).
   Dictionary text: CC-Canto single-character entries, then CC-CEDICT entries, then (if neither) CC-Canto multi-character
   words containing the character, written as "word: gloss". Romanization: Jyutping from CC-Canto (tone digits removed),
   else pinyin. Characters with no entry keep the mean row.
3. `teacher`: Qwen2.5-32B-Instruct writes 20 written-Cantonese sentences (Traditional characters) using the character,
   with English translations, given its dictionary text and Jyutping (same parsing, character check and 12-character leak
   guard against all Cantonese and English FLORES+ dev/devtest sentences as the pilot). Only the 27 rows are trained, from
   the `prior` rows (mean where there is no prior), on these pairs, 3 epochs, the fix's learning rate and batch size.

**Amendment 1 (2026-12-05, before any Cantonese run): written-Cantonese check on the teacher data.** Following the
"Mandarin wearing a dialect costume" risk in projects/chinese-varieties-mt/notes/plan.md, every generated sentence is
scored for written-Cantonese markers (係 嘅 唔 咗 啲 喺 佢 冇 嚟 咁 嗰 啱 乜 冇 睇 咩 嘢) against Mandarin markers
(是 的 不 了 在 他 她 没/沒 这/這 那 什么/什麼 么/麼 们/們 吗/嗎; both scripts, since the teacher writes Traditional — corrected
before any data existed). We report the share of kept pairs with more Cantonese than Mandarin markers,
overall and per character. The pairs are not filtered by it (fixed now, so the check cannot be tuned to the result); if under
half of the kept pairs read as Cantonese, the teacher condition is reported as testing Mandarin-register examples.

**Clarification (2026-12-05, before any run):** the 12-character leak guard is applied, as in the pilot, to the Chinese side
only, against the Cantonese and Taiwanese-Mandarin FLORES+ dev/devtest sentences (a 12-character English substring is not
a meaningful leak test); "and English" in item 3 above was a wording error.

**Evaluation.** NLLB-600M and NLLB-3.3B (3.3B in bf16 as in the hant runs), the 49 sentences, source tagged `zho_Hans` as
in the paper's Traditional/Cantonese runs (yue_Hant tag reported as a secondary check). Both judges (Qwen2.5-32B,
Gemma-2-27B) with the paper's word-level prompt, the 27 characters marked. Primary: judged-correct share per condition;
paired bootstrap over sentences for teacher - mean and prior - mean. Per-character examples are reported for every character.

**This is a case study, not a powered test.** 49 sentences and two dominant characters limit any claim; the decision it
informs is qualitative: does the method that works on simulated held-out characters also work on a real variety's own
characters? Caveats fixed now: Qwen may have seen FLORES+; the judges read Cantonese less reliably than Mandarin.

## Into-Chinese (requested 2026-12-05; design recorded here so both run on one plan)
English -> Chinese with the same new rows, the output masking removed so the decoder can write them (src/into_zh.py).
Per NLLB size: untouched baseline; the fix trained on the reversed mined pairs; and, on held-out split 2, mean / prior /
teacher (20 pairs) / every real pair for the held-out characters, mirroring the pilot. Primary measure: occurrence-level
recall and precision of the unknown (and held-out) characters against the Chinese references (src/into_zh.char_scores),
plus chrF; queued after the pilot's judges finish.
