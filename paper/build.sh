#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/source"
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex8 main
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
bibtex8 supplement
for i in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error main.tex
  pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
done
mkdir -p ../output/pdf ../qa/compile
cp main.pdf ../output/pdf/Census_Main.pdf
cp supplement.pdf ../output/pdf/Census_Supplement.pdf
cp main.log supplement.log ../qa/compile/
