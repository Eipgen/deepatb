#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir"

export PYTHONUNBUFFERED=TRUE

# The upstream trainer silently falls back to energy-only training when force
# fields are absent. Validate first so force_factor cannot be accidentally
# ignored because of an incomplete dataset.
python validate_force_data.py --raw train.raw valid.raw

{
    python -c 'import torch; print("# torch", torch.__version__); print("# cuda_available", torch.cuda.is_available()); print("# device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")'
    deepks train train_input.yaml -d train.raw -t valid.raw -o model.pth
    python evaluate_force_model.py --model model.pth --raw train.raw --split train
    python evaluate_force_model.py --model model.pth --raw valid.raw --split valid
} > log.iter 2> err.iter
