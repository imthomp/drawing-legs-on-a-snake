# Word-level check (native Chinese speaker)

Each row is one Chinese sentence from a news or Wikipedia test set. The word or name in 【】 contains a character that
some MT systems cannot read. Three English translations (A, B, C) are shown in random order; they come from different
systems and the order changes from row to row.

For each of A, B, C, decide only whether the 【】 word is translated correctly in context:
- **yes**: correct (any acceptable translation or romanization; for names, the standard romanization or English name),
- **partly**: recognizably right but flawed (e.g. one syllable of a name wrong, or a near-synonym that changes meaning slightly),
- **no**: wrong, missing, or garbled.

Ignore the quality of the rest of the sentence. The English reference is only a guide; it may itself be loose.

For rows with a `dictionary_target`, also say whether that English word/phrase is a correct translation of the 【】 word
in this sentence (yes/no). Leave it blank for name rows.

Please don't look up which system is which. About 100 rows; roughly 1–1.5 hours.

(If you are the second annotator: please label rows 1–30 only.)
