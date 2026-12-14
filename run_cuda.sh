#!/usr/bin/env bash
# Linux + NVIDIA. Example: CUDA_VISIBLE_DEVICES=0 ./run_cuda.sh --trials 5
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 SPMM_REQUIRE_CUDA=1
mkdir -p results/cuda
log="results/cuda/run-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
{
trap 'status=$?; printf "Exit status %d, log %s\n" "$status" "$log"' EXIT
printf 'CUDA run (UTC) %s\n' "$(date -u +%FT%TZ)"
printf 'Arguments:'
if (( $# )); then printf ' %q' "$@"; fi
printf '\n'
if command -v nvidia-smi >/dev/null; then nvidia-smi -L || true; fi

python3 - <<'PY'
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
if not sys.platform.startswith("linux"):
    raise SystemExit("NVIDIA CUDA runs require Linux with a visible GPU. No CPU fallback.")
import numpy as np
from scipy import sparse
from spmm.cuda_backend import CUDA, _F32, _INDEX_32I, _ROW_MAJOR, _CSR_ALG2

gpu = CUDA()  # checks device, loads cuSPARSE and compiles all kernels via NVRTC
print(platform.platform(), sys.version)
print(json.dumps(gpu.metadata(), indent=2))
# Standalone CUDA SDK: verify the installed header against our Generic API
# constants. Runtime-only installs are instead checked by the numerical tests.
root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
includes = [Path(root)/"include"] if root else []
if shutil.which("nvcc"):
    includes.append(Path(shutil.which("nvcc")).resolve().parents[1]/"include")
includes += [Path("/usr/local/cuda/include"), Path("/usr/include")]
include = next((p for p in includes if (p/"cusparse.h").is_file()), None)
if include:
    src = f"""
#include <cusparse.h>
static_assert(CUDA_R_32F == {_F32});
static_assert(CUSPARSE_INDEX_32I == {_INDEX_32I});
static_assert(CUSPARSE_ORDER_ROW == {_ROW_MAJOR});
static_assert(CUSPARSE_SPMM_CSR_ALG2 == {_CSR_ALG2});
static_assert(CUSPARSE_SPMM_ALG_DEFAULT == 0 && CUSPARSE_SPMV_ALG_DEFAULT == 0);
static_assert(CUSPARSE_OPERATION_NON_TRANSPOSE == 0 && CUSPARSE_INDEX_BASE_ZERO == 0);
"""
    subprocess.run([os.getenv("CXX", "c++"), "-I", str(include), "-std=c++17",
                    "-x", "c++", "-fsyntax-only", "-"], input=src, text=True, check=True)
    print("Verified enums in", include / "cusparse.h")
else:
    print("No standalone cusparse.h found. Verifying the loaded runtime numerically.")
a = sparse.csr_matrix(np.array([[1, 0, 3], [0, 2, -1]], dtype=np.float32))
b = np.arange(15, dtype=np.float32).reshape(3, 5)
x = gpu.array(b)
for method in ("csr", "cusparse", "cusparse2", "spmv"):
    plan = gpu.prepare(a, b.shape[1], method)
    np.testing.assert_array_equal(gpu.host(plan(x)), a @ b)
gpu.sync()
print("GPU preflight passed.")
PY

python3 -m unittest discover -s tests -p 'test_cuda_backend.py' -v
# The final --backend prevents later options from switching a GPU job to CPU.
python3 run.py all --out results/cuda "$@" --backend cuda
} 2>&1 | tee -a "$log"
