#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
partition=${SLURM_PARTITION:-main}
gpu_resource=${SLURM_GRES:-gpu:5090:1}
cpus=${SLURM_CPUS_PER_TASK:-4}
memory=${SLURM_MEM:-16G}
time_limit=${SLURM_TIME:-04:00:00}

# Activate the intended DeePaTB environment before invoking this script. Slurm
# exports that environment to the allocated GPU node.
srun \
    --partition="$partition" \
    --gres="$gpu_resource" \
    --cpus-per-task="$cpus" \
    --mem="$memory" \
    --time="$time_limit" \
    --chdir="$script_dir" \
    --export=ALL \
    bash train.sh
