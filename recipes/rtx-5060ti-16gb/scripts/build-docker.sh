#!/usr/bin/env bash
# Reproducible CUDA 13.4 + sm_120a + Zen 3 Release build via basalt-builder:cu13.4.
# Usage:
#   ./recipes/rtx-5060ti-16gb/scripts/build-docker.sh museglimmer [znver3]
#   ./recipes/rtx-5060ti-16gb/scripts/build-docker.sh mistral5 [znver3]
set -euo pipefail

MODEL="${1:?Usage: $0 <museglimmer|mistral5> [march=znver3]}"
MARCH="${2:-znver3}"
ROOT="$(git rev-parse --show-toplevel)"
JOBS="${JOBS:-14}"

mkdir -p "$ROOT/.ccache"

docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$ROOT:$ROOT" -w "$ROOT" \
  -e CCACHE_DIR="$ROOT/.ccache" -e CCACHE_BASEDIR="$ROOT" -e CCACHE_NOHASHDIR=1 -e HOME=/tmp \
  --entrypoint bash basalt-builder:cu13.4 -ec "
cmake -G Ninja -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DBASALT_BUILD_BENCH=ON \
  -DBASALT_MODELS=${MODEL} \
  -DBASALT_PYTHON_ENV=OFF \
  -DBASALT_CUDA_RUNPATH=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CXX_FLAGS=\"-O3 -DNDEBUG -march=${MARCH} -mtune=${MARCH}\" \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build -j ${JOBS} --target basalt basalt-bench
ls -lh bin/
"
