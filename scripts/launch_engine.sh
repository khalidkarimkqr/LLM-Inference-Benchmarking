#!/usr/bin/env bash
# Install engine into a dedicated environment or run inside its official container.
set -euo pipefail
: "${MODEL:?Set MODEL to your model ID or local path}"
engine=${1:?Specify vllm or sglang}; shift
case "$engine" in
 vllm) exec vllm serve "$MODEL" --host 127.0.0.1 --port "${PORT:-8000}" --tensor-parallel-size "${TP:-1}" "$@";;
 sglang) exec python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "${PORT:-8000}" --tp "${TP:-1}" "$@";;
 *) echo 'Unknown engine' >&2; exit 2;;
esac
