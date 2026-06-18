#!/bin/bash

module load apptainer

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# DEF_FILE=${1:-"$PROJECT_ROOT/containers/timing_env.def"}
DEF_FILE=${1:-"$PROJECT_ROOT/containers/timing_env-selfinstall.def"}
IMAGE_DIR=${IMAGE_DIR:-"/fred/oz022/wdong/tau_eos_radius/containers"}
echo "Project root: $PROJECT_ROOT"
echo "Definition file: $DEF_FILE"
echo "Image directory: $IMAGE_DIR"

mkdir -p "$IMAGE_DIR"

LOCKHASH=$(sha256sum \
    "$PROJECT_ROOT/uv.lock" \
    "$DEF_FILE" \
    | sha256sum \
    | cut -c1-12)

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