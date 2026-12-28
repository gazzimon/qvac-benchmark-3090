#!/usr/bin/env bash
# Builds llama-server and llama-quantize of QVAC Fabric 6193b2e with CUDA for sm_86 (RTX 3090), and the
# runtime image that serve.sh uses.   build-fabric.sh <source folder> [jobs=2]
# The build container has no driver, so it links against the libcuda stub of the toolkit (without it:
# "undefined reference to cuDeviceGet"). At run time the real libcuda of the driver is used.
set -euo pipefail
SRC=$(realpath -m "$1"); JOBS=${2:-2}; REV=6193b2ebae5ede478b7c69d8b98d4f9f38a279cc
[ -d "$SRC/.git" ] || git clone https://github.com/tetherto/qvac-fabric "$SRC"
git -C "$SRC" checkout --detach "$REV"
docker build -t bench-fabric-build - <<'D'
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git && rm -rf /var/lib/apt/lists/*
D
docker build -t bench-fabric-runtime - <<'D'
FROM nvidia/cuda:13.0.3-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 && rm -rf /var/lib/apt/lists/*
D
docker run --rm -i --cpus="$JOBS" --user "$(id -u):$(id -g)" -e HOME=/tmp -e JOBS="$JOBS" -v "$SRC":/src -w /src bench-fabric-build bash -s <<'I'
set -e
STUB=/tmp/cudastub; mkdir -p $STUB
ln -sf /usr/local/cuda/lib64/stubs/libcuda.so $STUB/libcuda.so
ln -sf /usr/local/cuda/lib64/stubs/libcuda.so $STUB/libcuda.so.1
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF \
  "-DCMAKE_EXE_LINKER_FLAGS=-L$STUB -Wl,-rpath-link,$STUB" "-DCMAKE_SHARED_LINKER_FLAGS=-L$STUB"
cmake --build build-cuda --target llama-server llama-quantize -j "$JOBS"
I
echo "FABRIC_BIN=$SRC/build-cuda/bin"
