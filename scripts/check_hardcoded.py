"""
check_hardcoded.py — Flag numeric literals in latex/main.tex that are not produced by SSOT macros.

Ignored: the preamble, comments, \\cite/\\ref/\\label/\\includegraphics/\\input arguments, table column
specs, LaTeX lengths, and an explicit allowlist of identifiers (model / dataset / tool names).
Exit code 1 if anything unexplained remains.
"""
import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parent.parent / 'latex' / 'main.tex'
EXTRA = []  # main.tex is self-contained since the 2026-12-07 rewrite (old sec_human.tex and the Codex draft are archived)
ALLOW = [
    r'opus-mt-zh-en', r'nllb-200-distilled-600M', r'NLLB-200', r'NLLB-600M', r'600M', r'Llama-3\.1-8B',
    r'Aya Expanse 8B', r'Qwen2\.5-32B', r'WMT19', r'WMT22', r'newstest2018', r'FLORES-101', r'UTF-8',
    r'COMET-22', r'kJapaneseOn', r'L\$k\$', r'Zh\$\\to\$Ja', r'Zh\$\\to\$En', r'\b0\b(?= \(zero-shot\))',
    r'(?<=Training pairs & )0', r'& 0 &', r'\\section\*?\{[^}]*\}', r'12 layers', r'6 layers', r'opus-mt (6 layers)',
    r'XLM-R', r'mBERT', r'\b(?:one|two|three|four)\b',
    r'NLLB-3\.3B', r'NLLB-200', r'Qwen2\.5-(?:0\.5|1\.5|3|7)B(?:-Instruct)?', r'M2M-100(?: 1\.2B)?', r'M2M-1\.2B', r'WMT20/21', r'WMT20', r'WMT21',
    r'\((?:1|2|3)\)~', r'\\PENDING(?:NOTE)?\{.*\}',
    r'KANJIDIC2', r'2013 Table of General Standard', r'\$R\^2\$', r's2tw', r'CC BY-SA 4\.0', r'WMT24\+\+', r'\bWMT24\b', r'Gemma-2-27B-it', r'Gemma-4-31B', r'Llama-3\.1(?:-8B(?:-Instruct)?)?', r'\$p<0\.05\$', r'MADLAD-400(?: 3B)?', r'mBART-50', r'NLLB-1\.3B', r'F\\textsubscript\{1\}',  # model / dataset names (v4)
    r'P\(\\textit\{yes\}\)>0\.5', r'95\\% CI', r'\b2:1\b',  # method settings: judge threshold, CI level, prior weight
    r'\$s_[1-5](?:,s_[1-5])?\$',  # held-out split labels s1-s5 (names, not quantities)
    r'\bA100\b', r'\bH100\b', r'\bbf16\b', r'\\texttt\{\\_s[0-9]\}',  # GPU / dtype names; split file suffixes (identifiers)
    r'\bM2M\b', r'MetricX-24', r'Qwen2\.5', r'(?<=& )3\.3B', r'(?<=& )7B', r'(?<=& )600M',  # model names (split table header)
]
STRIP = [
    r'%.*', r'\\(?:cite[pt]?|citealt|citealp|ref|label|includegraphics|input|bibliography|setlength|usepackage)\s*(?:\[[^\]]*\])?\{[^}]*\}',
    r'\\begin\{tabular\}\{[^}]*\}', r'\\cmidrule\([^)]*\)\{[^}]*\}', r'\\multicolumn\{\d+\}', r'\\multirow\{\d+\}',
    r'\{\d+(?:\.\d+)?pt\}', r'\\PENDING(?:NOTE)?\{[^}]*\}', r'\\[A-Za-z]+',
]


def scan(path, whole=False):
    text = path.read_text()
    start = 0 if whole else text.index(r'\begin{document}')
    body, flagged = text[start:], []
    for ln, line in enumerate(body.splitlines(), start=text[:start].count('\n') + 1):
        if line.lstrip().startswith('%'): continue
        s = line
        for pat in ALLOW:
            s = re.sub(pat, ' ', s)
        for pat in STRIP:
            s = re.sub(pat, ' ', s)
        for m in re.finditer(r'\d[\d,.]*', s):
            flagged.append((path.name, ln, m.group(), line.strip()[:110]))
    pend = [(path.name, ln) for ln, l in enumerate(text.splitlines(), 1) if re.search(r'\\PENDING(?:NOTE)?\{', l) and 'newcommand' not in l and not l.lstrip().startswith('%')]
    return flagged, pend


def main():
    flagged, pend = scan(TEX)
    for f in EXTRA:
        if f.exists():
            a, b = scan(f, whole=True); flagged += a; pend += b
    for fn, ln, num, ctx in flagged:
        print(f'  {fn}:{ln}: "{num}"  in: {ctx}')
    print(f'{len(flagged)} unexplained numeric literal(s); {len(pend)} \\PENDING marker(s) at {pend}')
    sys.exit(1 if flagged or pend else 0)


if __name__ == '__main__':
    main()
