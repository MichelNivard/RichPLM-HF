#!/bin/bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if ! command -v curl >/dev/null; then
    apt-get update -qq
    apt-get install -y --no-install-recommends curl
fi
python -m pip install -q --disable-pip-version-check 'numpy==2.2.6' 'pyarrow==20.0.0'
exec python -u hf90.py
