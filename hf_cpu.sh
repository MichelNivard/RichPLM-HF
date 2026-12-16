#!/bin/bash
set -euo pipefail
export PATH="$PWD/tools:$PATH"
chmod +x tools/mmseqs
python -m pip install -q --disable-pip-version-check 'numpy==2.5.5' 'pyarrow==26.0.1'
exec python -u hf_prepare.py /work/build catalog --repo "$OUTPUT_REPO"
