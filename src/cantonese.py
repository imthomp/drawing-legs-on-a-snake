"""cantonese.py — Dictionary text, romanization and register checks for the Cantonese zero-data case study
(notes/prereg_cantonese.md).

ZERO_CHARS        the 27 characters NLLB cannot read that occur in Cantonese FLORES+ only and have no training pair
parse_cccanto     CC-Canto / CC-CEDICT-style lines -> (trad, simp, pinyin, jyutping, glosses)
dictionary_text   per character: CC-Canto single-character glosses, else CC-CEDICT glosses, else "word: gloss" from
                  CC-Canto words containing it (the pre-registered order), with its source
jyutping_plain    toneless Jyutping reading (first single-character reading), else None
register_score    count of written-Cantonese vs Mandarin markers in a sentence (amendment 1)
select_teacher_pairs select the fixed first-n pairs for the experiment's zero-data characters
"""
import re

ZERO_CHARS = '㤿冚凑唙喐嗮噏噚囄囓孥孭憸抆揈揸摼撠攰樖欬燶葱蜎踭鯭鼆'
CANTO_MARKERS = ['係', '嘅', '唔', '咗', '啲', '喺', '佢', '冇', '嚟', '咁', '嗰', '啱', '乜', '睇', '咩', '嘢']
MANDARIN_MARKERS = ['是', '的', '不', '了', '在', '他', '她', '没', '沒', '这', '這', '那', '什么', '什麼', '么', '麼', '们', '們', '吗', '嗎']
_LINE = re.compile(r'^(\S+) (\S+) \[([^\]]*)\] \{([^}]*)\} /(.*)/(?:\s*#.*)?\s*$')  # some lines end '/ # adapted from cc-cedict'
_CEDICT = re.compile(r'^(\S+) (\S+) \[([^\]]*)\] /(.*)/\s*$')


def parse_cccanto(lines):
    """Entries (trad, simp, pinyin, jyutping, [glosses]) from CC-Canto lines; comments and malformed lines skipped."""
    out = []
    for line in lines:
        m = _LINE.match(line)
        if m and not line.startswith('#'):
            t, s, py, jy, g = m.groups()
            out.append((t, s, py, jy, [x for x in g.split('/') if x.strip()]))
    return out


def dictionary_text(ch, canto, cedict):
    """(text, source) for a character, in the pre-registered order; (None, None) if no dictionary has it.
    canto: parse_cccanto entries; cedict: {headword: [glosses]} (CC-CEDICT)."""
    single = [g for t, s, _, _, gs in canto if ch in (t, s) for g in gs]
    if single:
        return '; '.join(dict.fromkeys(single)), 'cc-canto'
    if cedict.get(ch):
        return '; '.join(cedict[ch]), 'cc-cedict'
    words = [f'{t}: {gs[0]}' for t, s, _, _, gs in canto if ch in t and len(t) > 1 and gs]
    if words:
        return '; '.join(dict.fromkeys(words[:5])), 'cc-canto-words'
    return None, None


def jyutping_plain(ch, canto):
    """Toneless Jyutping of the character's first single-character entry (e.g. 'zaa'), else None."""
    for t, s, _, jy, _ in canto:
        if ch in (t, s) and jy.strip():
            return re.sub(r'\d', '', jy.split()[0])
    return None


def register_score(zh):
    """(cantonese_markers, mandarin_markers) counted in a sentence; multi-character markers count once per occurrence."""
    return sum(zh.count(m) for m in CANTO_MARKERS), sum(zh.count(m) for m in MANDARIN_MARKERS if not (m in '么麼' and ('什' + m) in zh))


def select_teacher_pairs(pairs, chars, n):
    """Select preregistered teacher pairs: named characters only and generation rank below n."""
    chars = set(chars)
    return [pair for pair in pairs if pair['char'] in chars and pair['rank'] < n]
