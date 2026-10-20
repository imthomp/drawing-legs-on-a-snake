# Word-level check (native Chinese speaker)

Each row is one Chinese sentence from a news or Wikipedia test set. The word or name in 【】 contains a character that
some MT systems cannot read. Several English translations (A, B, ...) are shown in random order; they come from different
systems and the order changes from row to row.

For each translation shown, decide only whether the 【】 word is translated correctly in context:
- **yes**: correct (any acceptable translation or romanization; for names, the standard romanization or English name),
- **partly**: recognizably right but flawed (e.g. one syllable of a name wrong, or a near-synonym that changes meaning slightly),
- **no**: wrong, missing, or garbled.

Ignore the quality of the rest of the sentence. The English reference is only a guide; it may itself be loose.

For rows with a `dictionary_target`, also say whether that English word/phrase is a correct translation of the 【】 word
in this sentence (yes/no). Leave it blank for name rows.

The `traditional (Taiwan)` column shows the same sentence in traditional characters, if that is easier to read.
You may use a dictionary (e.g. Pleco or MDBG) for unfamiliar characters: the question is whether the translation is
correct, not whether you knew the character. Please do all rows.

Before starting, please fill in `proficiency.md` (first language, years of Chinese, which script you read).
There are two files: `items.csv` (rows 1–100, four translations A–D per row) and `items_zerodata.csv` (rows 101–160, two
translations A and B per row). Please do both, in either order, the same way.

Please don't try to find out which system is which. About 160 rows; roughly 2.5–3 hours, fine to split across sittings.
