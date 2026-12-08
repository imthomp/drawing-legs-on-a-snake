# ARR-style domain-expert review

## Summary

The paper studies a concrete deployed-MT failure: CJK characters absent from a closed tokenizer become `<unk>`, and it asks whether character structure, dictionary meaning, or LLM-written sentence usage is the best source for a single newly trainable embedding row. The experimental program is unusually ambitious: real-pair baselines, held-out-character zero-data conditions, four splits, two judges, generation metrics, low-resource languages, Cantonese, and appendices. The central empirical story is coherent: parts are near-neutral, dictionary initialization helps reading, and training on LLM-written examples helps both reading and writing. The stronger “usage” claim depends on one teacher model and inferentially asymmetric training arms. The prose is appropriately cautious about this limitation (main.tex:206-211).

**Overall score: 3/5**  
**Confidence: 4/5**

## Strengths

- [style] The problem is important and sharply scoped. Coverage data support the practical motivation, especially the claim that standard test sentences contain unreadable characters and low-data corpora leave many characters unpaired (main.tex:78-79).
- [minor] The frozen-transformer intervention is cleanly controlled: it adds rows, freezes the existing model, and ensures unchanged sentences stay byte-identical (main.tex:82, 98). This is a useful baseline against LoRA and tokenizer-substitution approaches.
- [minor] The writing analysis is a valuable correction to work that evaluates only encoder-side initialization. It tests whether an embedding can be emitted, not merely understood (main.tex:89, 137-145).
- [minor] The paper is appropriately cautious about pre-registration: the pilot/confirmation distinction and missed thresholds are reported rather than hidden (main.tex:92, 124-125). The LLM judges are presented as comparison instruments rather than as absolute truth (main.tex:87).
- [minor] The negative structure result is broad, with radicals, components, glyphs, strokes, phonetic series, and a model-state probing/erasure analysis (main.tex:109-110; appendix_tables.tex:1-18). It avoids the unsupported causal statement that the model “does not encode radicals”; the appendix reports probes and inconclusive erasure.

## Weaknesses

### Core novelty and framing

- [major] **The core result “usage = training on sentence pairs, definitions = initialization” is known in conceptually adjacent work, and the paper understates this overlap.** CoLLEGe explicitly describes itself as using “a small number of example sentences or definitions” to generate concept embeddings and performs meta-learning for concept acquisition (https://arxiv.org/abs/2403.15362). It also makes next-word prediction on forthcoming sentences part of its objective, so the paper’s usage mechanism is not genuinely a new primitive; what is new is its application to a frozen closed-vocabulary MT row and the explicit held-out-character/generation test. CoLLEGe is cited only as an “examples” method (main.tex:71), and the paper does not discuss its example-versus-definition contrast. The novelty is therefore the setting and matched experimental decomposition, not “parts vs. definitions vs. usage” as a general principle.

- [major] **Parts, definitions, and usage are not cleanly matched as evidence types.** The definition arm is a bare character paired with one sense, whereas the usage arm uses complete LLM-written source sentences containing the character (main.tex:132). The paper recognizes this and calls it one difference (main.tex:133), but then attributes the gain to “usage” on that basis. This is an identifiable confound between contextual supervision, input length, output English form, and number of lexical contexts. The matched coverage analysis is useful but descriptive and does not create the missing one-example-per-sense control (table_info.tex:1-24). **UNVERIFIED** that the mechanism is specifically meaning from usage rather than supervised token/context association.

- [major] **The confirmation result missed the pre-registered stronger bar.** The paper itself says neither pilot nor confirmation confirms the pre-registered threshold and then reports an exploratory pooled estimate of about three quarters (main.tex:124-125). Because the 20-example pilot observation led to changing the confirmation arm to 10 examples, this is a post-pilot adaptation followed by pooled descriptive inference (main.tex:123). The conclusion can report the estimate, but ARR readers may reasonably distinguish “usage beats prior” from “usage reaches 80% recovered gain”; the latter is not established as pre-specified.

- [major] **The generation conclusion is broad relative to the evidence.** The writing test is centered on NLLB tied embeddings and on two held-out splits (main.tex:137-145; table_writing.tex:1-28). It does not establish that every “encoder prior that looks helpful” breaks generation across all closed-vocabulary MT architectures. The claim is stronger in the abstract (“every parts- or definition-based embedding”) than the scope of the experiment: all families tested on NLLB, plus the stated ranges. Mark cross-model generalization **UNVERIFIED**.

### Low-resource and Chinese MT

- [major] **The low-resource claim is not directly a low-resource corpus result.** The main low-resource comparison is a characterization of chrF++ changes for Chinese-to-low-resource pairs, but the repaired NLLB model was trained on Chinese–English pairs (main.tex:98). It also remains a closed-vocabulary NLLB analysis rather than a trained or adapted low-resource MT system. The intervention may transfer usefulness to multilingual decoding, but the evidence does not demonstrate end-to-end low-resource MT gains from low-resource training data. Mark the broader “fix substantially improves low-resource MT” claim **UNVERIFIED** until the appendix low-resource table is interpreted with language-specific baselines and direct training.

- [major] **Cantonese is illustrative, not a stress test.** It has only \YYueN{} sentences and an LLM that covers 0/\YYueZeroChars{} characters as usable; Qwen stays near floor (main.tex:146). The paper states this limit honestly, but this case does not resolve whether prompt dictionaries or better Cantonese-generation data would work. It is better presented as a negative/coverage case than as a variety-level demonstration.

- [major] **The novelty-versus-prior-work discussion may overstate the Chinese-part prior.** Sub-character Chinese MT predates the frozen pretrained-model setting (main.tex:69), and several cited works decompose input or improve unseen-character inference. The paper does give a direct and appropriate contrast: prior work mostly trains models or modifies input from scratch, whereas this work freezes a pretrained model and asks for a row initialization (main.tex:69-71). The remaining novelty is therefore not “subcharacter structure”; it is that these priors fail to create useful output embeddings.

### Citations and prior-art characterization

- [major] **WECHSEL and FOCUS are correctly relevant but represented too generically.** The local citation records are valid:
  - WECHSEL is confirmed by ACL Anthology as NAACL 2022: https://aclanthology.org/2022.naacl-main.293/
  - FOCUS is confirmed as EMNLP 2023, DOI 10.18653/v1/2023.emnlp-main.829 and arXiv:2305.14481: https://aclanthology.org/2023.emnlp-main.829
  The local FOCUS entry lacks URL/DOI (custom.bib:224-229), but the citation itself is not fabricated. More importantly, WECHSEL and FOCUS initialize subword embeddings for tokenizer transfer; using character overlap or gloss neighbours is therefore close in mechanism but the paper’s held-out character unit is not the usual target-vocabulary unit. Its “FOCUS-style” variant should be described as an approximation, not a reproduction.

- [major] **DefinitionEMB should not be framed as established MT vocabulary-extension work.** The arXiv record is verified (2408.01308). It reconstructs embeddings for low-frequency *existing* tokens in encoder PLMs using dictionary definitions; it does not address unseen closed-vocabulary MT characters or generation (https://arxiv.org/abs/2408.01308). The paper distinguishes encoder LM work from its case (main.tex:71), but the DefinitionEMB discussion is only in the bibliography and not in a substantive comparative paragraph. That omission makes the novelty/difference less legible.

- [minor] **CoLLEGe is mispositioned as only an example-based method.** It supports example sentences and definitions (arXiv:2403.15362). Citing it only beside “examples” is incomplete and understates the prior art for using definitions and usage to generate concept embeddings.

- [minor] **MT-Patcher is cited but the citation metadata is unnecessarily stale.** The arXiv record confirms the work and comments “Accepted to NAACL-2024 main conference” (https://arxiv.org/abs/2403.09522). The local entry is an @misc with no conference metadata (custom.bib:852-859). A proper NAACL entry or arXiv DOI is preferable.

- [minor] **SynOPUS has current ACL metadata, but the local entry is dated only as arXiv.** Crossref and arXiv confirm the EMNLP 2025 main-conference paper, DOI 10.18653/v1/2025.emnlp-main.1408 (https://doi.org/10.18653/v1/2025.emnlp-main.1408; https://arxiv.org/abs/2505.14423). Updating custom.bib:878-885 from @misc to an inproceedings entry is needed for verification and bibliographic completeness.

- [minor] **Dictionary and rare-word prior work is accurate.** Hill et al. 2016 is verified as TACL 4, 17–30, DOI 10.1162/tacl_a_00080 (custom.bib:776-789). Schick & Schütze 2020 and Bahdanau et al. 2017 are also properly placed as contexts for form/context and on-the-fly embeddings.

- [style] The related work separates low-resource synthetic data, but SynOPUS and LexMatcher are different targets from per-character embedding teaching. The distinction is stated (main.tex:73), but the short paragraphs should explicitly say that corpus-wide synthetic data may improve training, while this work changes only one embedding row.

## Author questions

1. Can you provide an arm-matched analysis that distinguishes ten complete Chinese sentences from ten bare character–sense pairs, while holding character coverage and number of training targets constant?
2. Which claim is confirmatory versus descriptive after the failed pre-registered bar: usage > prior, recovered share, or a threshold of approximately 80%?
3. Can the definition prior be made a fairer comparator to CoLLEGe-style meta-learning—for example, by fitting a learned definition encoder on held-out characters under the same frozen-row path?
4. Is the generation result limited to tied NLLB embeddings, or will it hold for models whose input and output vocabularies are not tied?
5. How should the Cantonese “LLM knows the character” limitation affect the expected conclusion for rare or diachronically variable Chinese characters?

## Overall assessment

This is a solid, careful ARR-domain paper with a useful experimental setting and an important negative result. Its strongest contribution is negative and architectural: parts and static structure do not rescue unseen rows in pretrained MT, while usage supervision exposes decoder-side behavior. Its strongest positive claim is narrower than the abstract: LLM-written example pairs outperform a dictionary prior for reading and are the only tested zero-data evidence that enables writing on NLLB. The current citation and novelty treatment is serviceable, but CoLLEGe, WECHSEL/FOCUS, DefinitionEMB, and SynOPUS should be characterized more precisely. The weakest internal claim is that “usage” is isolated from a confounded source format; the current arm separation is close but incomplete.
