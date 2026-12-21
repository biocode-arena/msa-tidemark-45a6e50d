#!/bin/sh
# usage: run.sh <in.fasta> <out.afa> <threads>
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/bin/tidemark-generic"
if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo 2>/dev/null; then bin="$here/bin/tidemark-avx2"; fi
exec "$bin" "$here/params/pair_model.txt" "$1" "$2" "${3:-1}"
