#!/bin/zsh
# Builds the FEXCore static libraries fexbridge links, from FEX's pinned commit and the local
# patches in this folder. Cargo does not run this: run it once (and after a patch changes),
# then build with FEX_SPIKE_DIR=<dir> (build.rs reads <dir>/src/FEX and <dir>/build).
#
# Usage: build-fexcore.sh <dir> [jobs]
#   <dir>/src/FEX  a FEX checkout; cloned at the pinned commit if missing, the patches applied
#                  if they are not yet (an already patched tree is left as it is)
#   <dir>/build    the CMake build directory (configured if it has no build.ninja)
# Needs: git, cmake, ninja, Apple clang. On this Mac run it through the lock:
#   analysis/host/agents/locked.sh nice -n 5 zsh host/fexbridge/build-fexcore.sh <dir> 4
set -euo pipefail
HERE=${0:A:h}
DIR=${1:?usage: build-fexcore.sh <dir> [jobs]}
JOBS=${2:-4}
COMMIT=d663eb8ed82f76b40a20d35b886f17e9f5b067a0   # FEX "Merge pull request #6179 from lioncash/divr"
SRC=$DIR/src/FEX
BUILD=$DIR/build
COMPAT=$HERE/macos-compat
PATCHES=($HERE/patches/0001-macos.patch $HERE/patches/0002-monitorx-mwaitx.patch $HERE/patches/0003-xenora-bridge.patch)

if [[ ! -d $SRC/.git ]]; then
  mkdir -p $DIR/src
  git clone https://github.com/FEX-Emu/FEX.git $SRC
  git -C $SRC checkout --detach $COMMIT
  # Only the submodules FEXCore itself builds with.
  git -C $SRC submodule update --init --depth 1 External/fmt External/range-v3 External/rpmalloc External/unordered_dense External/xxhash
fi
[[ $(git -C $SRC rev-parse HEAD) == $COMMIT ]] || { echo "$SRC is not at $COMMIT"; exit 1; }
# (The patches touch some of the same lines, so "applied" is asked of the series: the last one.)
if git -C $SRC apply --check --reverse $PATCHES[-1] 2>/dev/null; then
  echo "the patches are applied already"
else
  for p in $PATCHES; do
    git -C $SRC apply --check $p || { echo "${p:t} does not apply: the tree differs"; exit 1; }
    git -C $SRC apply $p && echo "applied ${p:t}"
  done
fi

if [[ ! -f $BUILD/build.ninja ]]; then
  cmake -S $SRC -B $BUILD -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DCMAKE_ASM_COMPILER=/usr/bin/cc \
    "-DCMAKE_CXX_FLAGS=-isystem $COMPAT/include -include $COMPAT/fex_macos_compat.h" \
    -DBUILD_TESTING=OFF -DBUILD_THUNKS=OFF -DBUILD_FEXCONFIG=OFF -DBUILD_STEAM_SUPPORT=OFF \
    -DENABLE_LTO=ON -DENABLE_ASSERTIONS=OFF -DENABLE_CCACHE=OFF -DTUNE_CPU=apple-m4 -DTUNE_ARCH=generic \
    -DENABLE_FEX_ALLOCATOR=OFF -DENABLE_JEMALLOC_GLIBC_ALLOC=OFF -DENABLE_OFFLINE_TELEMETRY=OFF
fi
ninja -C $BUILD -j$JOBS FEXCore FEXCore_Base JemallocDummy fmt xxhash cephes_128bit softfloat_3e
echo "built: FEX_SPIKE_DIR=$DIR"
