#!/usr/bin/env bash
# Copy to configs/project_env.sh and customize paths for your local machine, then:
#   source configs/project_env.sh

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Please source this file: source configs/project_env.sh" >&2
    exit 1
fi

export EDGE_VLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# External datasets, base model, and SOT tracker
export BASE_MODEL_DIR="${BASE_MODEL_DIR:-${EDGE_VLM_ROOT}/models/original/InternVL3_5-2B}"
export FINETUNED_MODEL_DIR="${FINETUNED_MODEL_DIR:-${EDGE_VLM_ROOT}/models/finetuned/internvl3_5-2b-referring-tb256}"
export LASOT_ROOT="${LASOT_ROOT:-/path/to/datasets/sot/LaSOT}"
export LIGHTTRACK_ROOT="${LIGHTTRACK_ROOT:-/path/to/workspace/LightTrack}"

# Qualcomm QAIRT SDK (tested with 2.48.1) & Android NDK (tested with r27d)
export QAIRT_ROOT="${QAIRT_ROOT:-/path/to/qairt/2.48.1}"
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r27d}"
export QNN_SOC_ID="${QNN_SOC_ID:-87}"
export QNN_HTP_ARCH="${QNN_HTP_ARCH:-v81}"

# Optional: activate QAIRT environment if available
if [[ -f "${QAIRT_ROOT}/bin/envsetup.sh" ]]; then
    # shellcheck disable=SC1090
    source "${QAIRT_ROOT}/bin/envsetup.sh"
fi

export PYTHONPATH="${EDGE_VLM_ROOT}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${QAIRT_ROOT}/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
export PATH="${ANDROID_NDK_HOME}:${PATH}"
