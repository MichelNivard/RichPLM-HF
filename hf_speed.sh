#!/bin/bash
set -euo pipefail
unset PIP_CONSTRAINT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=4
export OMP_NUM_THREADS=2
python -m pip install -q --disable-pip-version-check --retries 4 --no-deps 'torchao==0.13.0'
exec python -u speed.py
