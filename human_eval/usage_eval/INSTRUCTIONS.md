# Instructions

Each row of `items.csv` is one machine translation of a Chinese sentence into English.

- `source`: the Chinese sentence. One or more characters are marked like 【鹏】.
- `reference`: a human English translation, as a guide.
- `translation`: a machine translation.

For each row, fill in `correct` with **yes** or **no**:

> Is the marked word translated correctly in this translation?

- Judge only the word the marked character belongs to (for example 大【鹏】 → the whole word), not the rest of the sentence.
- A translation different from the reference counts as correct if it is right in context (a synonym, or a name spelled
  differently but recognizably).
- If the word is missing, wrong, or only partly right, answer **no**.
- Rows with the same `item` number share a source; their translations come from different systems in random order.
  Label each row on its own.
- You may use a dictionary. Please do not search for where the translations came from.

Expected time: about 3-4 hours. Save the file as `annotator_<your initials>.csv` and send it back.
