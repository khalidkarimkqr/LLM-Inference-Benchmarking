#!/usr/bin/env bash
set -euo pipefail
engine=${ENGINE:-mock}
model=${MODEL:-fixture}
url=${URL:-http://127.0.0.1:8000/v1}
out=${OUT:-results/sweep}
mkdir -p "$out"
files=()
for c in 1 4 8 16; do
  f="$out/c${c}.json"
  python -m inferbench run --engine "$engine" --model "$model" --url "$url" --concurrency "$c" --requests "${REQUESTS:-64}" --words 128 --max-tokens 32 --shared-prefix 0.5 --output "$f"
  files+=("$f")
done
python -m inferbench compare "${files[@]}" --output "$out/comparison.md"
