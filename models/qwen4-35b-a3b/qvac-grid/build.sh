#!/usr/bin/env bash
# Builds QVAC Grid for the RTX 3090 (sm86) from commit 8189666 plus patches/qwen4-35b-a3b-sm86.patch.
#   GRID_DIR=<empty folder> CORES=3 ./build.sh
# Slow: it compiles the server and every kernel of the package. Watch the CPU temperature.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); : "${GRID_DIR:?}"; cores=${CORES:-3}
git clone https://github.com/tetherto/qvac-grid "$GRID_DIR/repo"
cd "$GRID_DIR/repo"; git checkout 8189666; git apply "$here/patches/qwen4-35b-a3b-sm86.patch"
docker build -f docker/build.Dockerfile -t qvac-grid-build-sm86 --build-arg QVAC_GRID_TORCH_CUDA_ARCH_LIST=8.6 .
mkdir -p "$GRID_DIR/build"
run() { docker run --rm --cpus="$cores" --user "$(id -u):$(id -g)" -e HOME=/tmp -e MAX_JOBS="$cores" -e CMAKE_BUILD_PARALLEL_LEVEL="$cores" \
  -v "$GRID_DIR/repo:/src" -v "$GRID_DIR/build:/build" -w /src qvac-grid-build-sm86 "$@"; }
run cmake --preset release-sm90 -B /build -DQVAC_GRID_CUDA_ARCH=86 -DQVAC_GRID_KERNEL_COMPILE_THREADS=1 \
  -DQVAC_GRID_PACKAGE_TEMPLATE_DIR=/src/kernels/packages/sm86
run cmake --build /build -j "$cores" --target artifacts qvac_grid_server
# writes the sizes and hashes of your kernels into the package manifest, which the server checks at start
run cmake --build /build -j "$cores" --target qvac_grid_refresh_packages
