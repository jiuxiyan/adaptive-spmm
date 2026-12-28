#!/usr/bin/env bash
# Run with bash in WSL2. Never install to system Python or to another project.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == rtx3080 ]] || { echo 'Expected rtx3080' >&2; exit 1; }
[[ $(uname -s) == Linux ]] || { echo 'Use Linux/WSL2' >&2; exit 1; }
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER
export PYTHONNOUSERSITE=1
envdir="$PWD/.venv-3080"
if [[ ! -e "$envdir" ]]; then
    /usr/bin/python3 -m venv --without-pip "$envdir"
fi
py="$envdir/bin/python"
"$py" -I - "$envdir" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
if p.is_symlink() or Path(sys.prefix).resolve() != p.resolve() or sys.prefix == sys.base_prefix:
    raise SystemExit("Expected a dedicated .venv-3080")
if sys.version_info[:2] != (3, 12):
    raise SystemExit("Use the Ubuntu 24.04 Python 3.12 interpreter")
PY
if ! "$py" -I -m pip --version >/dev/null 2>&1; then
    if ! "$py" -I -m ensurepip --upgrade; then
        # Ubuntu may omit ensurepip. Bootstrap from the PyPI wheel in a temp dir.
        "$py" -I - <<'PY'
from hashlib import sha256
import json, os, sys, subprocess, tempfile
from pathlib import Path
from urllib.request import urlopen
with urlopen("https://pypi.org/pypi/pip/25.3/json", timeout=45) as f:
    data = json.load(f)
wheel, = [r for r in data["urls"] if r["filename"] == "pip-25.3-py3-none-any.whl"]
if not wheel["url"].startswith("https://files.pythonhosted.org/"):
    raise SystemExit("unexpected package host")
with urlopen(wheel["url"], timeout=90) as f:
    buf = f.read()
if sha256(buf).hexdigest() != wheel["digests"]["sha256"]:
    raise SystemExit("pip wheel hash mismatch")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/wheel["filename"]
    path.write_bytes(buf)
    subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--no-index",
                    "--no-deps", "--ignore-installed", str(path)], cwd=tmp, check=True,
                   env=dict(os.environ, PYTHONPATH=str(path)))
PY
    fi
fi
pip3080() { "$py" -I -m pip --isolated --disable-pip-version-check "$@"; }
# First try the recorded R6 versions. Do not use an alternate stack silently.
case "${1:-reference}" in
    reference) packages=('numpy==2.5.5' 'scipy==1.18.1' 'cupy-cuda12x[ctk]==14.2.0') ;;
    compatible) packages=('cupy-cuda12x[ctk]>=14,<15') ;;
    *) echo 'Usage: bash scripts/rtx3080_env.sh [reference|compatible]' >&2; exit 2 ;;
esac
pip3080 install --only-binary=:all: -r requirements.txt "${packages[@]}"
pip3080 check
mkdir -p results/rtx3080
pip3080 freeze --all > "results/rtx3080/environment-$(date -u +%Y%m%dT%H%M%SZ).txt"
echo 'Next: source .venv-3080/bin/activate'
