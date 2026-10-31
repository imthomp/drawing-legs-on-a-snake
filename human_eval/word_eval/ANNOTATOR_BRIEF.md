# What to expect (annotator brief, DRAFT, not yet sent)

**Before sending:** fill in how/when to return the files and the compensation. Confirm the "not named" line. Replace the
worked example if a check finds its sentence in the packet; its outputs are illustrative, invented for this brief. If
screening rows are added, say the first rows are a warm-up. The 3-4 hour figure for non-native readers is an estimate.

You'll check whether machine translation systems got **one specific word or name** right in a Chinese sentence. You're
not grading the whole translation.

**Time:** about 2.5-3 hours if Chinese is your first language, likely 3-4 otherwise. Fine to split across sittings.

**Files:** `INSTRUCTIONS.md` (rules); `proficiency.md` (fill in first); `items.csv` (rows 1-100, four translations A-D);
`items_zerodata.csv` (rows 101-160, two translations A, B). Open the CSVs in Excel or Google Sheets and fill the empty columns.

**Each row** has the Chinese sentence with the word in 【】, the same sentence in Traditional characters, an English
reference (only a guide), and the outputs, shuffled on every row. For each output: is the 【】 word translated correctly in context?

- **yes**: correct (any acceptable translation; for names, the standard romanization or English name)
- **partly**: recognizably right but flawed (one syllable of a name wrong, or a near-synonym that slightly changes the meaning)
- **no**: wrong, missing, or garbled

Ignore everything else in the sentence.

**Example (illustrative).** 导演大【鹏】究竟如何面对这场"天意". Reference: *How did Da Peng face these "accidents"...*
- A: How did the director of the film deal with this sudden change... -> **no** (the name is gone)
- B: How exactly should director Da Peng face this "genius"... -> **yes** (name right; ignore "genius")
- C: How did director Da Pen face... -> **partly** (one syllable wrong)

**Extra column:** rows about ordinary words have a `dictionary_target`. Say yes/no: is that English word a correct
translation of the 【】 word in this sentence? Leave it blank on name rows.

**Rules:** use a dictionary freely (Pleco, MDBG). Don't try to work out which system is which. Don't edit translations or
reorder rows. Do every row; if unsure, give your best answer and use `notes`. Work on your own.

**Afterwards:** your labels are combined with two others' by majority vote and used to check the paper's automatic AI
judges against human readers. Proficiency answers are reported only in summary. You won't be named unless you agree.
