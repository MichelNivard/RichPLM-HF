#!/bin/bash
set -euo pipefail
unset PIP_CONSTRAINT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_COMPILE_THREADS=4
export OMP_NUM_THREADS=2
exec python -u matched.py
