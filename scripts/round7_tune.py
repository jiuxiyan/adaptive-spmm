"""Calibration-only R7 kernel sweep. Never any holdout or evaluation input.

Every arm of a route re-measures the same calibration inputs with the same
dense inputs, trial order and event protocol, and carries the same reference
paths, so each variant is compared inside its arm. The arms override the
locked parameters of cuda_backend through CUDA.r7_override; the formal run
never sets it. The output is development evidence for the locked parameters
(docs/round7/development_4060.md), not a formal result.

  python3 scripts/round7_tune.py stream|split|wide|all
"""
import argparse
import datetime
from itertools import islice, product
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT))

from scripts.round5_pilot import revision
from spmm import bounded, datasets, round7_synthetic as synth
from spmm.cuda_backend import R7_STREAM_COLS
from spmm.experiment import write_rows
from spmm.round6_score import check_timing
from spmm.stats import read

ROUNDS, EVENTS, COUNTS = 3, (2, 1, 8), (1, 32)
BASE, WIDE = (1, 4, 16, 32), (64, 128)
STREAM_V = {1: 1, 4: 1, 16: 1, 32: 1, 64: 2, 128: 4}
# Widths of an arm that cannot run every width of its block: the eight-warp
# stream kernels are compiled from 16 columns on.
ARM_WIDTHS = {("stream", "warps8"): {"base": (16, 32)}}


def inputs(small=2):
    for name, a in synth.inputs("fit7"):
        yield name, a
    for name, a in islice(datasets.calibration(), small):
        yield name, a


def arms(route):
    """(label, override, methods) of every arm; the references come first."""
    if route == "stream":
        refs = ["compact", "direct_compact", "tail_cta", "stream7_compact"]
        # The sweep of 2026-12-29 ran the pinned staging under the name stream7
        # and the direct copies as stream7_direct; after its decision the
        # protocol path stream7 is the direct upload and the control is
        # stream7_pinned (docs/round7/development_4060.md, section 9).
        out = [("locked", None, refs + ["stream7"]), ("pinned", None, refs + ["stream7_pinned"])]
        for v in (1, 2, 4):
            # The largest instantiated variant of every width not above v.
            out.append((f"v{v}", {"stream_v": {k: max(c for c in R7_STREAM_COLS[k] if c <= v) for k in STREAM_V}},
                        refs + ["stream7"]))
        out.append(("warps8", {"stream_warps": 8}, refs + ["stream7"]))
        return out, {"base": BASE, "wide": WIDE}
    if route == "split":
        refs = ["compact", "tail_cta", "balance", "split"]
        out = [(f"l{limit}_s{segment}", {"split": (limit, segment)}, refs + ["split_tail7"])
               for limit in (1024, 4096) for segment in (256, 512)]
        out.append(("single_cta", None, refs + ["split7_single"]))
        return out, {"base": BASE, "wide": WIDE}
    refs = ["direct_vec", "sorted_vec", "direct_wide", "sorted_wide"]
    out = [(f"v{a}_{b}", {"wide_v": {64: a, 128: b}}, refs + ["wide7", "bucket7"])
           for a, b in ((1, 2), (2, 4), (1, 1), (2, 2))]
    out.append(("warps8", {"wide_warps": 8}, refs + ["wide7", "bucket7"]))
    out.append(("window128", {"window": 128}, refs + ["wide7", "bucket7"]))
    return out, {"wide": WIDE}


def summarize(folder, route, plan):
    """Median total, prepare and call time per matrix, width, count and method
    of every arm, and the ratio of every non-reference path to each reference."""
    rows = []
    for label, _, methods in plan:
        for block in ("base", "wide"):
            stem = f"{route}_{label}_{block}"
            if not (folder/f"{stem}_raw.csv").exists():
                continue
            groups = {}
            for r in read(folder/f"{stem}_raw.csv"):
                check_timing(r)
                groups.setdefault((r["matrix"], int(r["k"]), int(r["N"]), r["method"]), []).append(r)
            events = {(r["matrix"], int(r["k"]), r["method"]): float(r["device_ms"])
                      for r in read(folder/f"{stem}_events.csv")}
            for (name, k, n, method), runs in sorted(groups.items()):
                rows.append(dict(arm=label, matrix=name, k=k, N=n, method=method,
                                 total_ms=median(float(x["total_ms"]) for x in runs),
                                 prepare_ms=median(float(x["prepare_ms"]) for x in runs),
                                 call_ms=median(float(x["call_ms"]) for x in runs),
                                 device_ms=events.get((name, k, method), ""),
                                 trials=len(runs)))
    write_rows(folder/f"tune_rows_{route}.csv", rows)
    refs = [m for m in plan[0][2] if m not in ("stream7", "split_tail7", "wide7", "bucket7", "stream7_pinned")]
    lookup = {(r["arm"], r["matrix"], r["k"], r["N"], r["method"]): r for r in rows}
    ratios = []
    for label, _, methods in plan:
        for r in rows:
            if r["arm"] != label or r["method"] in refs:
                continue
            for ref in refs:
                base = lookup.get((label, r["matrix"], r["k"], r["N"], ref))
                if base:
                    ratios.append(dict(arm=label, method=r["method"], reference=ref, matrix=r["matrix"],
                                       k=r["k"], N=r["N"], ratio=base["total_ms"]/r["total_ms"],
                                       prepare_ratio=base["prepare_ms"]/r["prepare_ms"],
                                       call_ratio=base["call_ms"]/r["call_ms"],
                                       device_ratio=(base["device_ms"]/r["device_ms"]
                                                     if base["device_ms"] != "" and r["device_ms"] != "" else "")))
    write_rows(folder/f"tune_ratios_{route}.csv", ratios)
    summary = []
    labels = [a[0] for a in plan]
    candidates = tuple(dict.fromkeys(m for a in plan for m in a[2] if m not in refs))
    for label, method, ref in product(labels, candidates, refs):
        for k in BASE + WIDE:
            for n in COUNTS:
                sel = [x for x in ratios if (x["arm"], x["method"], x["reference"], x["k"], x["N"])
                       == (label, method, ref, k, n)]
                if sel:
                    summary.append(dict(arm=label, method=method, reference=ref, k=k, N=n, cells=len(sel),
                                        geomean=float(np.exp(np.mean([np.log(x["ratio"]) for x in sel]))),
                                        prepare_geomean=float(np.exp(np.mean([np.log(x["prepare_ratio"]) for x in sel]))),
                                        call_geomean=float(np.exp(np.mean([np.log(x["call_ratio"]) for x in sel]))),
                                        min_ratio=min(x["ratio"] for x in sel), max_ratio=max(x["ratio"] for x in sel)))
    write_rows(folder/f"tune_summary_{route}.csv", summary)
    return rows, summary


def run(route, folder):
    from spmm.cuda_backend import CUDA
    plan, blocks = arms(route)
    state = dict(route=route, status="incomplete", git=revision(), arms=[a[0] for a in plan], rounds=ROUNDS,
                 counts=COUNTS, events=EVENTS, clocksource=Path("/sys/devices/system/clocksource/clocksource0/current_clocksource").read_text().strip())
    (folder/"status.json").write_text(json.dumps(state, indent=2))
    device = CUDA()
    state["device"] = device.metadata()
    (folder/"status.json").write_text(json.dumps(state, indent=2))
    for label, override, methods in plan:
        device.r7_override = override
        for block, widths in blocks.items():
            if block == "wide" and route == "stream" and label not in ("locked", "pageable", "warps8", "v1", "v2", "v4"):
                continue
            widths = ARM_WIDTHS.get((route, label), {}).get(block, widths)
            stem = f"{route}_{label}_{block}"
            print(f"=== {stem}", flush=True)
            bounded.run(device, folder, stem, ROUNDS, widths, COUNTS, False, methods, inputs(),
                        EVENTS, adaptive=())
    device.r7_override = None
    rows, summary = summarize(folder, route, plan)
    state.update(status="tuned", rows=len(rows))
    (folder/"status.json").write_text(json.dumps(state, indent=2))
    for r in summary:
        if r["method"] in ("stream7", "split_tail7", "wide7", "bucket7", "stream7_pinned"):
            print(f"{r['arm']:<12} {r['method']:<14} vs {r['reference']:<16} k={r['k']:>3} N={r['N']:>2} "
                  f"gm={r['geomean']:.3f} min={r['min_ratio']:.3f} max={r['max_ratio']:.3f} cells={r['cells']}")
    return rows, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("stream", "split", "wide", "all"))
    parser.add_argument("--out", type=Path, help="reuse an existing tuning directory")
    args = parser.parse_args()
    routes = ("stream", "split", "wide") if args.route == "all" else (args.route,)
    base = args.out or ROOT/"results"/f"R7_TUNE_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
    base.mkdir(parents=True, exist_ok=True)
    print(base, flush=True)
    for route in routes:
        run(route, base)
