#!/bin/bash
# Build the two versions of the paper from latex/main.tex (single source); everything is written to latex/build/:
#   ARR  : acl [review] option (anonymous author block, line numbers), anonymous repository link
#   arXiv: acl [preprint] option (author shown, page numbers, no line numbers), public repository link
# Usage: ARR_URL=https://anonymous.4open.science/r/... ARXIV_URL=https://github.com/... bash scripts/build_versions.sh
# Without the URLs, the link stays a visible [PENDING] marker.
set -e
cd "$(dirname "$0")/../latex"
module load texlive/2024 2>/dev/null || true
mkdir -p build
for v in arr arxiv; do
  if [ $v = arr ]; then opt=review; url=${ARR_URL:-}; else opt=preprint; url=${ARXIV_URL:-}; fi
  sed "s/\\\\usepackage\[review\]{acl}/\\\\usepackage[$opt]{acl}/" main.tex > build/main_$v.tex
  if [ -n "$url" ]; then sed -i "s|\\\\providecommand{\\\\CodeURL}{[^%]*}|\\\\providecommand{\\\\CodeURL}{\\\\url{$url}}|" build/main_$v.tex; fi
  latexmk -interaction=nonstopmode -halt-on-error build/main_$v.tex > build/$v.log 2>&1  # latexmkrc: xelatex, output in build/
  cp build/main_$v.pdf build/paper_$v.pdf
  echo "$v: $(grep -o 'Output written.*' build/main_$v.log)"
done
grep -c "Anonymous ACL submission" <(strings build/paper_arr.pdf) >/dev/null 2>&1 || true
