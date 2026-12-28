"""RTX 3080 R1 starter. GPU access only for preflight/pilot, no official timing here."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
from scipy.sparse import csr_matrix

from scripts import round7_pilot as pilot
from spmm import bounded, dispatch_v6, experiment, probe_v6
from spmm import round7_design as design, round7_inputs as xl, round7_solver as solver
from spmm import round7_synthetic as synthetic

BRANCH = "rtx3080"
PROTOCOL = "rtx3080/r1"
DEV = (
    ("spikes", 12287, 16384, 308001),
    ("cluster", 49153, 65536, 308002),
    ("medium", 114689, 262144, 308003),
    ("ultra", 262147, 524288, 308004),
)
LOCK = ROOT / "docs/rtx3080/r1/dev3080.csv"


def dev_rows():
    """Generate records independently of the training and test inventories."""
    seen = set(design.identities().values())
    for kind, m, n, seed in DEV:
        for shared in (False, True):
            name = f"dev3080_{kind}_{int(shared)}"
            spec = synthetic.Spec(name, m, n, kind, seed, shared)
            a = synthetic.build(spec)
            checksum = experiment.digest(a)
            if checksum in seen:
                raise ValueError("overlapping dev input: " + name)
            seen.add(checksum)
            yield dict(matrix=name, rows=m, cols=n, nnz=int(a.nnz), seed=seed,
                       share=int(shared), sha256=checksum), a


def dev_inputs():
    with LOCK.open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for expected, (row, a) in zip(rows, dev_rows(), strict=True):
        if expected != {k: str(v) for k, v in row.items()}:
            raise ValueError("bad dev3080 lock: " + row["matrix"])
        yield row["matrix"], a
        del a


def public_files():
    """Original compressed/file hashes. Never fetch or extract in this check."""
    from spmm import public_data, holdout, holdout3, large_inputs, round6_public
    for src in (public_data, holdout, holdout3, large_inputs):
        for name, (url, checksum, *_) in src.SOURCES.items():
            local = (Path(scipy.__file__).parent / url[len(public_data._SCIPY):]
                     if url.startswith(public_data._SCIPY) else None)
            yield name, url, Path(url).name, checksum, local
    with round6_public.MANIFEST.open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            yield r["matrix"], r["url"], Path(r["url"]).name, r["source_sha256"], None
    for r in json.loads(xl.MANIFEST.read_text(encoding="utf8")):
        yield r["matrix"], r["url"], "round7/" + Path(r["url"]).name, r["source_sha256"], None


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def cache_report(root):
    rows = []
    for name, url, filename, checksum, local in public_files():
        path = root / filename
        if path.is_file():
            state = "verified" if file_hash(path) == checksum else "mismatch"
        elif local is not None and local.is_file() and file_hash(local) == checksum:
            state = "scipy_fixture"
        else:
            state = "missing"
        rows.append(dict(name=name, source=url, file=filename, sha256=checksum, status=state))
    if len(rows) != 24 or len({r["file"] for r in rows}) != 24:
        raise ValueError("public input inventory drift")
    return dict(files=rows, ready=sum(r["status"] in ("verified", "scipy_fixture") for r in rows))


def plan():
    op, app, p = design.plan(), solver.plan(), pilot.plan()
    totals = op["totals"]
    observed = (len(op["calibration_units"]), len(op["test_units"]), len(op["fixed_pool"]),
                len(op["schedules"]), totals["calibration"]["raw"], totals["evaluation"]["raw"],
                totals["evaluation"]["primary"], op["separate_stress"]["raw"], p["timings"],
                p["events"], *(app["counts"][k] for k in ("formal", "diagnostic", "ablation")))
    if observed != (39, 48, 17, 15, 214272, 478062, 819, 2538, 1488, 248, 3456, 1152, 864):
        raise ValueError(f"R1 inventory drift: {observed}")
    return dict(protocol=PROTOCOL, status="planned_only", branch=BRANCH,
                dev_lock_sha256=file_hash(LOCK), pilot=p, operator=totals,
                calibration_primary=48*5*3, global_pool=op["fixed_pool"],
                schedules=op["schedules"], targets=op["targets"],
                stress=op["separate_stress"], solver_counts=app["counts"],
                memory_model=list(xl.plan()))


def check_device(name, cc, sms, total):
    if not (re.fullmatch(r"(?:NVIDIA )?(?:GeForce )?RTX 3080", name.strip())
            and str(cc).replace(".", "") == "86" and int(sms) == 68
            and 9 * 2**30 < int(total) <= 10 * 2**30):
        raise RuntimeError(f"expected desktop RTX 3080 10 GiB, CC 8.6, 68 SM; got {name}, {cc}, {sms}, {total}")


def revision():
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if branch != BRANCH:
        raise RuntimeError("GPU work must run on rtx3080")
    state = pilot.revision()
    if state["dirty"]:
        raise RuntimeError("commit reviewed changes on rtx3080 before GPU work")
    return dict(branch=branch, **state)


def smoke(device):
    a = csr_matrix(np.array([[1, -2, 0], [0, 0, 0], [0, 3, 1], [1, 0, -1]], np.float32))
    a64 = a.astype(np.float64)
    checks = []
    for k in (4, 128):
        x = np.arange(3*k, dtype=np.float32).reshape(3, k) / np.float32(32)
        for method in ("cusparse", "compact", "tail_cta"):
            apply = device.prepare(a, k, method)
            outputs = [(v, apply(device.array(v))) for v in (x, x + np.float32(.25))]
            device.sync()
            for v, y in outputs:
                rel, component = experiment.check(device.host(y), a64 @ v, abs(a64) @ abs(v))
                checks.append(dict(k=k, method=method, rel=rel, component=component))
    return checks


def preflight():
    rev = revision()
    import cupy as cp
    from spmm.cuda_backend import CUDA
    if cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("select exactly one NVIDIA GPU")
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = props["name"]
    if isinstance(name, bytes):
        name = name.decode()
    check_device(name, cp.cuda.Device().compute_capability, props["multiProcessorCount"],
                 props["totalGlobalMem"])
    device = CUDA()
    probe_v6.warmup()
    checks = smoke(device)
    bounded._trim(device)
    free, total = map(int, cp.cuda.runtime.memGetInfo())
    info = dict(protocol=PROTOCOL, status="preflight_checked", git=rev, device=device.metadata(),
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                sms=int(props["multiProcessorCount"]), l2_bytes=int(props["l2CacheSize"]),
                free_bytes=free, total_bytes=total, host_available_bytes=bounded._available(),
                checks=checks)
    if revision() != rev:
        raise RuntimeError("source changed during preflight")
    return device, info


def run_pilot():
    device, info = preflight()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results/rtx3080" / f"RTX3080_PILOT_{stamp}-{os.getpid()}"
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    status = out / "status.json"
    state = dict(pilot.plan(), environment=info)
    state.update(protocol=PROTOCOL, status="incomplete")
    status.write_text(json.dumps(state, indent=2))
    rows = []
    for block, (widths, methods) in pilot.BLOCKS.items():
        bounded.run(device, out, "pilot_" + block, pilot.ROUNDS, widths, pilot.COUNTS,
                    False, methods, synthetic.inputs("fit7"), pilot.EVENTS, adaptive=(),
                    extra_features=dispatch_v6.extra)
        rows.extend(pilot.audit(out, block))
    if len(rows) != 80 or revision() != info["git"] or device.metadata() != info["device"]:
        raise RuntimeError("pilot grid, device or revision changed")
    experiment.write_rows(out / "pilot_pairs.csv", rows)
    state.update(status="pilot_checked", groups=len(rows))
    status.write_text(json.dumps(state, indent=2, allow_nan=False))
    return dict(status=state["status"], groups=len(rows), run_id=out.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["plan", "dev", "cache", "preflight", "pilot"])
    step = parser.parse_args().step
    if step == "plan":
        result = plan()
    elif step == "dev":
        result = [dict(name=name, nnz=int(a.nnz), sha256=experiment.digest(a))
                  for name, a in dev_inputs()]
    elif step == "cache":
        result = cache_report(ROOT / "data/public")
    elif step == "preflight":
        result = preflight()[1]
    else:
        result = run_pilot()
    print(json.dumps(result, indent=2, allow_nan=False))
    if step == "cache" and result["ready"] != 24:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
