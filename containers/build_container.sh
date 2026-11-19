#!/bin/bash
set -euo pipefail

module load apptainer

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEF_FILE=${1:-"$PROJECT_ROOT/containers/timing_env.def"}
IMAGE_DIR=${IMAGE_DIR:-"/fred/oz022/wdong/tau_eos_radius/containers"}
echo "Project root: $PROJECT_ROOT"
echo "Definition file: $DEF_FILE"
echo "Image directory: $IMAGE_DIR"

mkdir -p "$IMAGE_DIR"

LOCKHASH=$({
    sha256sum \
    "$PROJECT_ROOT/pyproject.toml" \
    "$PROJECT_ROOT/uv.lock" \
    "$DEF_FILE" || exit
    # Match the Rust recipe's %files inputs; never hash target/ or local wheels.
    if [ "$(basename "$DEF_FILE")" = "timing_env-rust.def" ]; then
        find "$PROJECT_ROOT/rust_core/Cargo.toml" \
            "$PROJECT_ROOT/rust_core/Cargo.lock" \
            "$PROJECT_ROOT/rust_core/pyproject.toml" \
            "$PROJECT_ROOT/rust_core/build.rs" \
            "$PROJECT_ROOT/rust_core/cbindgen.toml" \
            "$PROJECT_ROOT/rust_core/src" \
            -type f -print0 | sort -z | xargs -0 sha256sum
    fi
} | sha256sum | cut -c1-12)

IMAGE_NAME=$(basename "$DEF_FILE" .def)-${LOCKHASH}.sif
IMAGE_PATH="$IMAGE_DIR/$IMAGE_NAME"

if [ -f "$IMAGE_PATH" ]; then
    echo "Using existing image: $IMAGE_PATH"
else
    echo "Building image: $IMAGE_PATH"
    cd "$PROJECT_ROOT"
    apptainer build "$IMAGE_PATH" "$DEF_FILE"
fi

echo "$IMAGE_PATH"
