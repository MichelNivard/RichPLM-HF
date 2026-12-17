#!/bin/bash
set -euo pipefail
export PATH="$PWD/tools:$PATH"
chmod +x tools/mmseqs
python -m pip install -q --disable-pip-version-check 'numpy==2.5.5' 'pyarrow==26.0.1'
args=()
case "${RICHPLM_PROFILES:-0}" in
    0) ;;
    1) args+=(--profiles) ;;
    *) echo "Invalid RICHPLM_PROFILES setting" >&2; exit 2 ;;
esac
exec python -u hf_prepare.py /work/build catalog --repo "$OUTPUT_REPO" "${args[@]}"
