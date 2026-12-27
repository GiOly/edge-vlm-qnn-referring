#!/usr/bin/env bash
# Cross-compile the native Android AArch64 QNN Direct VLM runner and/or libEdgeVLM.so SDK for Qualcomm SM8850.
#
# Usage:
#   bash cpp/build_android_runner.sh [OUT_BIN]          # Backward-compatible CLI runner build
#   bash cpp/build_android_runner.sh --sdk [OUT_DIR]    # Build libEdgeVLM.so, libEdgeVLM_jni.so, test_edge_vlm_sdk, edgevlm_qnn
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
QAIRT_ROOT="${QAIRT_ROOT:-/path/to/qairt/2.48.1}"
ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-/opt/android-ndk-r27d}"
NDK_BIN="${ANDROID_NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
NDK_CXX="${NDK_BIN}/aarch64-linux-android34-clang++"

if [[ ! -x "${NDK_CXX}" ]]; then
    echo "Android NDK compiler not found: ${NDK_CXX}" >&2
    echo "Set ANDROID_NDK_HOME or source configs/project_env.sh first." >&2
    exit 1
fi

COMMON_FLAGS=(-std=c++17 -O3 -march=armv8.2-a+dotprod+fp16 -pthread)
LINK_16K=(-static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)

if [[ "${1:-}" == "--sdk" ]]; then
    OUT_DIR="${2:-${ROOT}/artifacts/e2e_vlm_sm8850_v3/sdk_arm64}"
    mkdir -p "${OUT_DIR}"

    echo "[1/4] Building libEdgeVLM.so (Python-free Android HAL C ABI, 16KB aligned)..."
    "${NDK_CXX}" "${COMMON_FLAGS[@]}" -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
      -DEDGEVLM_NO_MAIN -DVLM_ALGO_EXPORT \
      -I"${ROOT}/cpp" -I"${ROOT}/cpp/include" -I"${QAIRT_ROOT}/include/QNN" \
      -shared -Wl,-soname,libEdgeVLM.so \
      -Wl,--version-script="${ROOT}/cpp/ExportApi.map" \
      "${LINK_16K[@]}" \
      "${ROOT}/cpp/edgevlm_qnn.cpp" "${ROOT}/cpp/edge_vlm_api.cpp" \
      -ldl -lm \
      -o "${OUT_DIR}/libEdgeVLM.so"

    echo "[2/4] Building libEdgeVLM_jni.so (thin Android JNI wrapper)..."
    "${NDK_CXX}" "${COMMON_FLAGS[@]}" -fPIC -fvisibility=hidden \
      -I"${ROOT}/cpp" -I"${ROOT}/cpp/include" \
      -shared -Wl,-soname,libEdgeVLM_jni.so \
      "${LINK_16K[@]}" \
      "${ROOT}/cpp/edge_vlm_jni.cpp" \
      -L"${OUT_DIR}" -lEdgeVLM -ldl -lm \
      -o "${OUT_DIR}/libEdgeVLM_jni.so"

    echo "[3/4] Building test_edge_vlm_sdk (standalone Python-free persistent SDK runner)..."
    "${NDK_CXX}" "${COMMON_FLAGS[@]}" \
      -I"${ROOT}/cpp" -I"${ROOT}/cpp/include" \
      "${LINK_16K[@]}" \
      "${ROOT}/cpp/test_edge_vlm_sdk.cpp" \
      -L"${OUT_DIR}" -lEdgeVLM -Wl,-rpath,'$ORIGIN' -ldl -lm \
      -o "${OUT_DIR}/test_edge_vlm_sdk"

    echo "[4/4] Building edgevlm_qnn (backward-compatible CLI runner)..."
    "${NDK_CXX}" "${COMMON_FLAGS[@]}" \
      -I"${ROOT}/cpp" -I"${QAIRT_ROOT}/include/QNN" \
      "${LINK_16K[@]}" \
      "${ROOT}/cpp/edgevlm_qnn.cpp" \
      -ldl -lm \
      -o "${OUT_DIR}/edgevlm_qnn"

    ls -lh "${OUT_DIR}/libEdgeVLM.so" "${OUT_DIR}/libEdgeVLM_jni.so" "${OUT_DIR}/test_edge_vlm_sdk" "${OUT_DIR}/edgevlm_qnn"
    echo "Built SM8850 AArch64 SDK suite in: ${OUT_DIR}"
    exit 0
fi

OUT_BIN="${1:-${ROOT}/artifacts/e2e_vlm_sm8850/edgevlm_qnn}"
mkdir -p "$(dirname "${OUT_BIN}")"
"${NDK_CXX}" "${COMMON_FLAGS[@]}" \
  -I"${ROOT}/cpp" -I"${QAIRT_ROOT}/include/QNN" \
  "${LINK_16K[@]}" \
  "${ROOT}/cpp/edgevlm_qnn.cpp" \
  -ldl -lm \
  -o "${OUT_BIN}"

ls -lh "${OUT_BIN}"
echo "Built SM8850 AArch64 runner: ${OUT_BIN}"
