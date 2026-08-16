#!/bin/bash
# Submit from the repository root:
#   sbatch benchmark/ozstar_gpu_bench.sbatch

#SBATCH --job-name=pkf-bench
#SBATCH --output=benchmark/logs/pkf-bench-%j.out
#SBATCH --error=benchmark/logs/pkf-bench-%j.err
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=4G

set -euo pipefail

# Point this at your OzSTAR virtualenv activation script before submitting.
source /fred/oz022/wdong/tau_eos_radius/activate_venv.sh

cd "${SLURM_SUBMIT_DIR}"
mkdir -p benchmark/logs benchmark/results

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [ -d "src" ]; then
  export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
fi

python benchmark/bench_parallel_kf.py \
  --device gpu \
  --device_index 0 \
  --n_warmup 5 \
  --n_iter 50 \
  --out "benchmark/results/pkf-bench-${SLURM_JOB_ID}.json"
