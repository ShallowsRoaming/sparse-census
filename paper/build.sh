#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p output/pdf
for name in main supplement; do
    (cd source && tectonic --keep-logs "$name.tex")
done
cp source/main.pdf output/pdf/Census_Main.pdf
cp source/supplement.pdf output/pdf/Census_Supplement.pdf
