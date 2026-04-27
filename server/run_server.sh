#!/usr/bin/env bash
# Launch the AdaFace embedding server inside the dedicated `adaface` conda env.
# Any extra arguments are forwarded to adaface_server.py (e.g. --port 9000).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_BASE="${CONDA_BASE:-/home/avlab/anaconda3}"

# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate adaface

cd "${PROJECT_ROOT}"
exec python "${SCRIPT_DIR}/adaface_server.py" "$@"
