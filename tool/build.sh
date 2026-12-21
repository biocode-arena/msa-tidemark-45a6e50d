#!/bin/sh
# Build Tidemark in place: one binary for AVX2+FMA machines, one portable.
set -eu
cd "$(dirname "$0")"
PATH="/opt/nbb-agent-env/bin:$PATH"; export PATH
CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O3 -fno-math-errno -Wall -Wno-psabi -Wno-ignored-attributes -static-libstdc++ -static-libgcc -pthread"
SRC="src/main.cpp src/pipeline.cpp src/assemble.cpp src/pair_hmm.cpp src/residue_model.cpp src/options.cpp src/fasta.cpp"
mkdir -p bin
$CXX $FLAGS -mavx2 -mfma -o bin/tidemark-avx2 $SRC &
first=$!
$CXX $FLAGS -o bin/tidemark-generic $SRC
wait $first
