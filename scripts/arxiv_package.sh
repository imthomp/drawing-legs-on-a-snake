#!/bin/bash
# arXiv package: arXiv compiles with pdfLaTeX, so the XeLaTeX preamble (fontspec + xeCJK) is swapped for the standard ACL
# pdfLaTeX fonts (times, T1) and CJKutf8 (Arphic gbsn) for the Chinese examples. Builds from latex/build/main_arxiv.tex (made by
# build_versions.sh), bundles the .bbl and every input, then rebuilds the tarball in a clean directory with pdfLaTeX only
# (no bibtex), as arXiv does. Output: latex/build/arxiv_src.tar.gz and latex/build/arxiv_check.pdf
set -e
cd "$(dirname "$0")/../latex"
module load texlive/2024 2>/dev/null || true
W=build/arxiv_src; rm -rf $W build/arxiv_clean; mkdir -p $W/figures
python3 - <<'P'
import re
s = open('build/main_arxiv.tex', encoding='utf-8').read()
i = s.index('\\usepackage{fontspec}'); j = s.index('\n', s.index('\\setmonofont'))
s = s[:i] + '\\usepackage[T1]{fontenc}\n\\usepackage{times}\n\\usepackage{inconsolata}' + s[j:]
i = s.index('\\usepackage{xeCJK}'); j = s.index('\n}\n', s.index('}{%', i)) + len('\n}')  # through the end of \IfFontExistsTF
s = s[:i] + '\\usepackage{CJKutf8}' + s[j:]
# CJKutf8 needs the text wrapped: the whole body, in the Arphic GB song font (in TeX Live and on arXiv)
s = s.replace('\\begin{document}', '\\begin{document}\n\\begin{CJK}{UTF8}{gbsn}', 1)
s = s.replace('\\end{document}', '\\end{CJK}\n\\end{document}', 1)
open('build/arxiv_src/main.tex', 'w', encoding='utf-8').write(s)
P
for f in $(grep -o '\\input{[^}]*}' $W/main.tex | sed 's/\\input{\(.*\)}/\1/'); do cp $f.tex $W/; done
cat $W/*.tex | grep -o '\\includegraphics\(\[[^]]*\]\)\?{[^}]*}' | sed 's/.*{\(.*\)}/\1/' | while read g; do cp $g $W/$g; done
cp acl.sty custom.bib acl_natbib.bst $W/ 2>/dev/null || true
(cd $W && pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex > pdflatex.log)
rm -f $W/custom.bib
(cd $W && tar czf ../arxiv_src.tar.gz main.tex main.bbl *.tex *.sty *.bst figures)
mkdir -p build/arxiv_clean && tar xzf build/arxiv_src.tar.gz -C build/arxiv_clean
(cd build/arxiv_clean && pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex > clean.log 2>&1) || true
cp build/arxiv_clean/main.pdf build/arxiv_check.pdf
echo "undefined refs/cites: $(grep -c 'undefined' build/arxiv_clean/main.log)"; grep -m3 'undefined\|Missing character' build/arxiv_clean/main.log || true
echo "pages: $(grep -o 'Output written.*' build/arxiv_clean/main.log)"
