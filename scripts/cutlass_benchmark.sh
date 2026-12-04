#!/usr/bin/env bash
# Requires a locally built NVIDIA CUTLASS profiler. This invokes upstream kernels.
set -euo pipefail
: "${CUTLASS_PROFILER:?Set path to cutlass_profiler}"
mkdir -p results
"$CUTLASS_PROFILER" --operation=Gemm --m=1024 --n=4096 --k=4096 --A=f16:row --B=f16:column --C=f16:row --output=results/cutlass_gemm "$@"
