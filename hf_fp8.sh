#!/bin/bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m pip install -q --disable-pip-version-check --retries 5 --no-deps 'torchao==0.13.0' 'numpy==2.2.6'
exec python -u fp8_pilot.py
