#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m pip install -q --disable-pip-version-check 'numpy==2.2.6'
cmd=(python -u hf_train.py /work --repo "$OUTPUT_REPO" --pack-rev "$PACK_REV" --minutes "$TIME_LIMIT_MIN")
if [ -n "${RESUME_REV:-}" ]; then cmd+=(--resume-rev "$RESUME_REV"); fi
exec "${cmd[@]}"
