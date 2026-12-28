"""Calibration-only R7 pilot. Uses existing kernels, never any holdout."""
import argparse
import datetime
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT))

from scripts.round5_pilot import revision
from spmm import bounded, dispatch_v6, probe_v6, round7_synthetic as synth
from spmm.experiment import write_rows
from spmm.round6_score import check_timing
from spmm.stats import read

BASE = ("cusparse", "compact", "direct_compact", "balance", "tail_cta")
BLOCKS = {"base": ((4, 16, 32), BASE),
          "wide": ((64, 128), BASE+("direct_vec", "sorted_vec", "sorted_wide"))}
NAMES = tuple(s.name for s in synth.FIT)
COUNTS, ROUNDS, EVENTS = (1, 32), 3, (8, 3, 16)


def plan():
    events = len(NAMES)*sum(len(ks)*len(paths) for ks, paths in BLOCKS.values())
    return dict(status="planned_only", pilot_only=True, names=NAMES, blocks=BLOCKS,
                counts=COUNTS, rounds=ROUNDS, events=events,
                event_protocol=EVENTS, timings=events*len(COUNTS)*ROUNDS)


def audit(folder, block):
    widths, methods = BLOCKS[block]
    prefix = "pilot_"+block
    if json.loads((folder/f"{prefix}_skipped.json").read_text()) != []:
        raise ValueError("pilot skips")
    specs = synth.manifest()
    meta = read(folder/f"{prefix}_matrices.csv")
    if (len(meta) != len(NAMES) or {r["matrix"]: r["sha256"] for r in meta} !=
            {m: specs[m]["sha256"] for m in NAMES}):
        raise ValueError("pilot identity")
    wanted = set(product(NAMES, widths, methods))
    for r in read(folder/f"{prefix}_events.csv"):
        key = r["matrix"], int(r["k"]), r["method"]
        values = json.loads(r["windows_ms"])
        if (key not in wanted or len(values) != EVENTS[1] or not all(0 < v < math.inf for v in values)
                or not math.isclose(median(values), float(r["device_ms"]), rel_tol=1e-10)):
            raise ValueError("pilot event")
        wanted.remove(key)
    if wanted:
        raise ValueError("missing pilot events")
    wanted = set(product(NAMES, widths, COUNTS, methods, range(ROUNDS)))
    times = {}
    for r in read(folder/f"{prefix}_raw.csv"):
        key = r["matrix"], int(r["k"]), int(r["N"]), r["method"], int(r["trial"])
        if key not in wanted or r["chosen"] != r["method"]:
            raise ValueError("pilot trial")
        wanted.remove(key)
        times.setdefault(key[:-1], []).append(check_timing(r))
    if wanted:
        raise ValueError("missing pilot trials")
    for m, k, n in product(NAMES, widths, COUNTS):
        costs = {method: median(times[m, k, n, method]) for method in methods}
        row = next(r for r in meta if r["matrix"] == m)
        yield dict(matrix=m, k=k, N=n, best=min(costs, key=costs.get),
                   compact_over_tail=costs["compact"]/costs["tail_cta"],
                   direct_over_sorted=costs["direct_vec"]/costs["sorted_vec"] if block == "wide" else "",
                   longest=row["ptr_longest"], sampled_longest=row["probe_sampled_longest"],
                   sample_ms=row["dec_dp_ms"], pointers_ms=row["dec_dt_ms"])


def run(folder):
    from spmm.cuda_backend import CUDA
    state = dict(plan(), status="incomplete", git=revision())
    status = folder/"status.json"
    status.write_text(json.dumps(state, indent=2))
    if state["git"]["dirty"]:
        raise RuntimeError("commit changes before the diagnostic")
    device = CUDA()
    state["device"] = device.metadata()
    if device.name != "cuda" or not re.search(r"\bRTX 4060(?: Laptop)?(?: GPU)?$", state["device"]["device"]):
        raise RuntimeError("expected RTX 4060")
    probe_v6.warmup()
    rows = []
    for block, (widths, methods) in BLOCKS.items():
        bounded.run(device, folder, "pilot_"+block, ROUNDS, widths, COUNTS, False, methods,
                    synth.inputs("fit7"), EVENTS, adaptive=(), extra_features=dispatch_v6.extra)
        rows.extend(audit(folder, block))
    if revision() != state["git"] or device.metadata() != state["device"]:
        raise RuntimeError("device or revision changed")
    write_rows(folder/"pilot_pairs.csv", rows)
    state.update(status="pilot_checked", groups=len(rows))
    status.write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    if parser.parse_args().dry_run:
        print(json.dumps(plan(), indent=2))
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        result = ROOT/"results"/f"R7_PILOT_{stamp}-{os.getpid()}"
        result.mkdir(parents=True)
        print(result, flush=True)
        run(result)
