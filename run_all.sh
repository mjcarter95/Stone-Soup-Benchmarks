#!/usr/bin/env bash
# Generate ground truth + shared noise, build C++ variants, run everything on CPU, plot.
# Sources in src/; writes data/, build/, results/ (float32), results_f64/ (float64), figures/.
# Python env: ./env (override with PY=...). DTYPES="float32 float64" by default.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT/src"
PY=${PY:-$ROOT/env/bin/python}
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1
mkdir -p "$ROOT/build"
$PY generate.py
declare -A CPP=(
    [cpp_O0]="-O0" [cpp_O1]="-O1" [cpp_O2]="-O2" [cpp_O3]="-O3"
    [cpp_O3_native]="-O3 -march=native"
    [cpp_O3_native_fastmath]="-O3 -march=native -ffast-math"
)
for dtype in ${DTYPES:-float32 float64}; do
    export PF_DTYPE=$dtype
    if [ "$dtype" = float64 ]; then sfx=_f64; real=double; else sfx=; real=float; fi
    mkdir -p "$ROOT/results$sfx"
    for name in cpp_O0 cpp_O1 cpp_O2 cpp_O3 cpp_O3_native cpp_O3_native_fastmath; do
        g++ -std=c++17 ${CPP[$name]} -DREAL=$real -o "$ROOT/build/$name$sfx" pf.cpp
        "$ROOT/build/$name$sfx" "$ROOT/data" "$ROOT/results$sfx/$name.csv"
        $PY -c "from common import RESULTS, save; import numpy as np; d=np.loadtxt(RESULTS/'$name.csv',delimiter=',',skiprows=1); save('$name', d[:,0], d[:,1])"
    done
    $PY pf_numpy.py
    $PY pf_scipy.py
    $PY pf_stonesoup.py
    $PY pf_numba.py
    $PY pf_jax.py
    $PY plot.py
done
