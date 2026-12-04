#!/usr/bin/env bash
#SBATCH --job-name=inferbench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
set -euo pipefail
: "${MODEL:?Set MODEL before submitting}"
export TP=${TP:-2}
export PORT=${PORT:-8000}
engine=${ENGINE:-vllm}
mkdir -p "results/${SLURM_JOB_ID}"
log="results/${SLURM_JOB_ID}/server.log"
bash scripts/launch_engine.sh "$engine" "$@" > "$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then break; fi
  kill -0 "$pid" || { cat "$log"; exit 1; }
  sleep 2
done
curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null
nvidia-smi -q > "results/${SLURM_JOB_ID}/gpu.txt"
ENGINE="$engine" URL="http://127.0.0.1:${PORT}/v1" OUT="results/${SLURM_JOB_ID}" bash scripts/sweep.sh
