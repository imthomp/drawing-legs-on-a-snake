"""paper_text.py — Small parsers for the LaTeX paper source, shared by audits and tests."""
import re
from pathlib import Path

CITE = re.compile(r'\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}')
NEWCOMMAND = re.compile(r'^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$')


def cited_keys(tex_files):
    """Citation keys used in the given LaTeX files (\\cite, \\citep, \\citet, \\citealp, ... with optional [..] args),
    in first-use order, without duplicates."""
    keys = []
    for f in tex_files:
        for m in CITE.finditer(Path(f).read_text(encoding='utf-8')):
            keys += [k.strip() for k in m.group(1).split(',') if k.strip()]
    return list(dict.fromkeys(keys))


def read_macros(path):
    """{name: display} for the one-line \\newcommand definitions written by scripts/generate_macros_v2.py."""
    out = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        m = NEWCOMMAND.match(line)
        if m:
            out[m.group(1)] = m.group(2)
    return out
