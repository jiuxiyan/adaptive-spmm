"""Run the RTX 4060 protocol from a Git checkout or a source archive.

Usage: python3 execute_4060.py
Optional: copy a prefilled cache to data/public/ before starting. The same
SHA-256 and shape checks are applied to cached and downloaded data.

Only full/ contains candidate public results. The console, status, smoke run
and diagnostic ZIP are local. This tool never publishes or changes Git state.
"""
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import traceback
import zipfile

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "cal_raw.csv": 2000, "test_raw.csv": 13650, "test_matrices.csv": 14,
    "test_events.csv": 630, "solve_raw.csv": 400, "projection_check.csv": 15,
}


def sources():
    """Scope the local source snapshot to the benchmark and its tests."""
    files = [Path(name) for name in ("execute_4060.py", "requirements.txt", "viewer.html.in",
                                     "run_cuda.sh", "run.py", "verify.py", "report.py",
                                     "scripts/export_results.py")]
    files.extend(p for p in Path("spmm").glob("*") if p.suffix in (".py", ".cpp", ".cu"))
    files.extend(Path("tests").glob("test_*.py"))
    return sorted(p for p in files if p.is_file() and not p.is_symlink())


def source_digest(files):
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def revision(files):
    """Read HEAD and tracked status without refreshing the on-disk index."""
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args],
                                       stderr=subprocess.DEVNULL, timeout=20)

    empty = dict(git_head=None, git_dirty=None, sources_tracked=None)
    try:
        # Avoid attributing an extracted archive to an unrelated ancestor repo.
        if git("rev-parse", "--show-prefix").strip():
            return empty
        head = git("rev-parse", "--verify", "HEAD").decode("ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head):
            return empty
        dirty = bool(git("status", "--porcelain=v1", "--untracked-files=no"))
        tracked = set(git("ls-files", "-z").split(b"\0"))
        return dict(git_head=head, git_dirty=dirty,
                    sources_tracked=all(os.fsencode(p.as_posix()) in tracked for p in files))
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return empty


def device_info():
    if sys.platform != "linux":
        raise RuntimeError("Use Linux or WSL2 Ubuntu. No CPU fallback.")
    python = shutil.which("python3")
    if not python or Path(python).absolute().parent != Path(sys.executable).absolute().parent:
        raise RuntimeError("Activate the environment and run with python3.")
    import cupy as cp
    import numpy as np
    import scipy

    if cp.cuda.runtime.is_hip or not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError("No CUDA device is visible.")
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = props["name"]
    name = (name.decode() if isinstance(name, bytes) else str(name)).strip()
    if not re.fullmatch(r"(?:NVIDIA )?(?:GeForce )?RTX 4060(?: Laptop GPU)?", name):
        raise RuntimeError(f"Detected {name}. Select an RTX 4060 via CUDA_VISIBLE_DEVICES.")
    return dict(gpu=name, gpu_bytes=int(props["totalGlobalMem"]), cupy=cp.__version__,
                numpy=np.__version__, scipy=scipy.__version__,
                cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                cuda_driver=cp.cuda.runtime.driverGetVersion())


def audit_full(folder, public):
    def read_json(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    def rows(name):
        with (folder / name).open(encoding="utf-8", newline="") as src:
            yield from csv.DictReader(src)

    device = None
    for phase in ("cal", "test", "solve"):
        meta = read_json(phase + "_run.json")
        if (meta["backend"] != "cuda" or meta["device"]["device"] != public["gpu"]
                or meta["rounds"] != 5 or (device is not None and device != meta["device"])):
            raise RuntimeError(f"Inconsistent CUDA measurement source for {phase}.")
        device = meta["device"]
    if not read_json("test_run.json")["public"]:
        raise RuntimeError("Full evaluation did not include public inputs.")
    public["counts"] = {name: sum(1 for _ in rows(name)) for name in EXPECTED}
    public["unconverged"] = sum(r["ok"] != "True" for r in rows("solve_raw.csv"))
    public["skips"] = {p: len(read_json(p + "_skipped.json")) for p in ("cal", "test")}

    # verify.py audits raw wall-clock and solver trials. Check the separate
    # CUDA-event grid and single-step projection checks here too.
    events = set()
    for row in rows("test_events.csv"):
        ms = float(row["device_ms"])
        if not (math.isfinite(ms) and ms > 0):
            raise RuntimeError("Invalid CUDA event interval.")
        events.add((row["matrix"], int(row["k"]), row["method"]))
    test = read_json("test_run.json")
    methods = set(test["methods"]) - {"adaptive", "v0", "no_cost", "no_width"}
    grid = {(r["matrix"], k, method) for r in rows("test_matrices.csv")
            for k in test["widths"] for method in methods}
    public["events_complete"] = events == grid and len(events) == public["counts"]["test_events.csv"]
    projections = set()
    for row in rows("projection_check.csv"):
        projections.add((row["matrix"], int(row["q"]), int(row["rhs"])))
        if not (0 <= float(row["orthogonality"]) < 1e-5
                and 0 <= float(row["relative_to_fp64"]) < 1e-4
                and 0 <= float(row["residual_ratio"]) <= 1 + 1e-6):
            raise RuntimeError("Invalid single-step projection.")
    public["projections_complete"] = projections == {
        (name, q, s) for name in ("bcsstk17", "sherman3", "bar")
        for q, s in ((1, 1), (4, 4), (8, 16), (16, 16), (32, 32))
    }


def main():
    os.chdir(ROOT)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
    target = Path("results") / ("RTX4060_" + stamp)
    target.mkdir(parents=True)
    log, smoke, full = target / "console.log", target / "smoke", target / "full"
    package = Path(f"RTX4060_return_{stamp}.zip")
    public = dict(run_id=target.name, status="incomplete", timestamp=stamp, python=platform.python_version(),
                  system="WSL2" if "microsoft" in platform.release().lower() else platform.system(),
                  gpu=None, counts={}, skips={}, unconverged=None)
    # Local-only details may contain paths or the user's terminal messages.
    local = {}
    files = sources()
    public.update(revision(files), source_sha256=source_digest(files))

    def run(*args):
        local["last_command"] = " ".join(args)
        with log.open("a", encoding="utf-8") as out:
            print("$", *args, file=out, flush=True)
            print("$", *args, flush=True)
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as proc:
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    print(line, end="", flush=True)
                if proc.wait():
                    raise RuntimeError("Failed: " + local["last_command"])

    try:
        public.update(device_info())
        print(json.dumps(public, indent=2), flush=True)
        run("bash", "run_cuda.sh", "--no-public", "--trials", "1", "--out", str(smoke))
        run("python3", "verify.py", str(smoke))
        run("python3", "-m", "spmm.public_data")
        run("bash", "run_cuda.sh", "--trials", "5", "--out", str(full))
        run("python3", "verify.py", str(full))
        audit_full(full, public)
        public["status"] = "verified"
    except (Exception, KeyboardInterrupt):
        local["error"] = traceback.format_exc()
        print(local["error"], file=sys.stderr)
        with log.open("a", encoding="utf-8") as out:
            out.write(local["error"])
    finally:
        end_files = sources()
        end_revision = revision(end_files)
        public.update({key + "_end": value for key, value in end_revision.items()})
        public["source_sha256_end"] = source_digest(end_files)
        public["source_changed"] = public["source_sha256_end"] != public["source_sha256"]
        if public["status"] == "verified" and (
            public["counts"] != EXPECTED or any(public["skips"].values()) or public["unconverged"]
            or not public["events_complete"] or not public["projections_complete"]
            or public["source_changed"] or public["git_head"] != public["git_head_end"]
            or public["git_dirty"] is not False or public["git_dirty_end"] is not False
            or not public["sources_tracked"] or not public["sources_tracked_end"]
        ):
            public["status"] = "review"
        if full.is_dir():
            (full / "provenance.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
        (target / "status.json").write_text(json.dumps({**public, **local}, indent=2) + "\n", encoding="utf-8")
        with zipfile.ZipFile(package, "x", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(target.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    archive.write(path, path.relative_to(target))
            for path in end_files:
                archive.write(path, "source/" + path.as_posix())
        print("Status:", public["status"], "Local diagnostics:", package, flush=True)
    return {"verified": 0, "review": 2, "incomplete": 1}[public["status"]]


if __name__ == "__main__":
    sys.exit(main())
