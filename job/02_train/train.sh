#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir"

export PYTHONUNBUFFERED=TRUE

# Allow callers to select either the default joint energy+force config
# (train_input.yaml) or the energy-only config (train_energy_input.yaml).
train_config="${TRAIN_CONFIG:-train_input.yaml}"

force_enabled=$(
    python - "$train_config" <<'PY'
import re
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
text = config_path.read_text(encoding="utf-8")

force_factor = 0.0
try:
    from ruamel.yaml import YAML

    data = YAML(typ="safe").load(text) or {}
    force_factor = float((data.get("train_args") or {}).get("force_factor", 0.0))
except Exception:
    match = re.search(r"^\s*force_factor\s*:\s*([0-9eE.+-]+)", text, re.MULTILINE)
    if match:
        force_factor = float(match.group(1))

print("1" if force_factor > 0.0 else "0")
PY
)

if [[ "$force_enabled" == "1" ]]; then
    # The upstream trainer silently falls back to energy-only training when
    # force fields are absent. Validate first so force_factor cannot be
    # accidentally ignored because of an incomplete dataset.
    python validate_force_data.py --raw train.raw valid.raw
fi

{
    python -c 'import torch; print("# torch", torch.__version__); print("# cuda_available", torch.cuda.is_available()); print("# device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")'
    deepks train "$train_config" -d train.raw -t valid.raw -o model.pth
    if [[ "$force_enabled" == "1" ]]; then
        python evaluate_force_model.py --model model.pth --raw train.raw --split train
        python evaluate_force_model.py --model model.pth --raw valid.raw --split valid
    fi
} > log.iter 2> err.iter
