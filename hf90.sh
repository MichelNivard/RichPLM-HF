#!/bin/bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if ! command -v curl >/dev/null; then
    apt-get update -qq
    apt-get install -y --no-install-recommends curl
fi
# The PyTorch in NVIDIA 25.06 was built against the NumPy 1.x ABI.
python -m pip install -q --disable-pip-version-check 'numpy==1.26.4' 'pyarrow==19.0.1'
python -c 'import numpy, torch; torch.from_numpy(numpy.zeros(1))'
exec python -u hf90.py
