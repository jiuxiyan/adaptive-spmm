"""Freeze metadata-only *online* policies, then independently rescore R7 raw trials.

First run with --freeze after fixed calibration, before the first evaluation.
No performance data or timings are embedded. Operator grid only. See protocol
for the separate solver, provenance, trace, failure and numerical checks.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median

from . import round7_design as d, round6_score as old
from .dispatch_v3 import horizon
from .dispatch_v6 import MIN_UNITS, scale
from .round6_baselines import ranking, gm

WIDTHS = d.WIDTHS["base"] + d.WIDTHS["wide"]
V = "adaptive_v7"


def key(method, rows, k, n):
    args = {"scale": scale(rows), "k": k, "N": n}
    return tuple(args[f] for f in d.FEATURES[method])


def fit(cells, units):
    """cells[(name,k,N)] = rows, path -> median total_ms. No extrapolation."""
    if not units or set(cells) != set(product(units, WIDTHS, d.COUNTS)):
        raise ValueError("incomplete calibration grid")
    primary = []
    for (_, k, n), (rows, times) in cells.items():
        if (rows <= 0 or set(times) != set(d.candidates(k))
                or not all(isfinite(t) and t > 0 for t in times.values())):
            raise ValueError("incorrect fixed calibration paths or times")
        if d.prev.scope(k, n) == "primary":
            primary.append(times)
    reference = ranking(primary, d.FIXED)
    rules = []
    for method, fields in d.FEATURES.items():
        bins = defaultdict(list)
        for (name, k, n), (rows, times) in cells.items():
            if ("k" not in fields and k == 1) or ("N" not in fields and n == 16):
                continue
            bins[key(method, rows, k, n)].append((units[name], times))
        domain = {"scale": range(3), "k": WIDTHS, "N": d.COUNTS}
        for idx in product(*(domain[f] for f in fields)):
            group = bins[idx]
            count = len({u for u, _ in group})
            fallback = "scale" in fields and count < MIN_UNITS
            if fallback:
                # "scale" always comes first. Do not add a hidden feature.
                group = [v for b, g in bins.items() if b[1:] == idx[1:] for v in g]
            pool = d.candidates(dict(zip(fields, idx)).get("k", 4), method)
            path = next(iter(ranking([t for _, t in group], pool)))
            rules.append(dict(method=method, key=list(idx), path=path, units=count, fallback=fallback))
    return dict(selected=next(iter(reference)), ranking=list(reference),
                calibration_cells=len(primary), rules=rules)


class Metadata:
    """Attach the same object to backend.v6_tables for each of d.FEATURES."""
    def __init__(self, frozen):
        self.lookup = {(r["method"], tuple(r["key"])): r["path"] for r in frozen["rules"]}

    def entry(self, row, k, reuse, mode, trace=None):
        if k not in WIDTHS:
            raise ValueError("unregistered width")
        path = self.lookup[mode, key(mode, int(row["rows"]), k, horizon(reuse))]
        if trace is not None:
            trace.update(mode="D0", default=path, final=path, switched=False)
        return path

    def select(self, A, k, reuse, mode, trace=None):
        return self.entry({"rows": A.shape[0]}, k, reuse, mode, trace)


def calibration(folder):
    units = {m: i for i, group in enumerate(d.calibration_units()) for m in group}
    cells = {cell: (shape[0], {m: median(t) for m, t in times.items()})
             for cell, times, _, shape, _ in old._blocks(folder, d.CAL, design=d)}
    result = fit(cells, units)
    result["raw_sha256"] = {stem: sha256((folder/stem).read_bytes()).hexdigest()
                            for stem in (f"{p}_{b}_raw.csv" for p in d.CAL for b in d.WIDTHS)}
    return result


def freeze(folder):
    if ((folder/"public7_stress_raw.csv").exists() or
            any((folder/f"{p}_{b}_raw.csv").exists() for p in d.TEST for b in d.WIDTHS)):
        raise ValueError("evaluation already started")
    result = calibration(folder)
    with (folder/"metadata7.json").open("x", encoding="utf8") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return result


def compare(cells, fixed, best):
    if not cells:
        raise ValueError("empty score grid")
    labels = [c[1] for c in cells]

    def pair(left, right):
        return old.paired([c[0][left] for c in cells], [c[0][right] for c in cells], labels)

    out = {label: dict(baseline=b, candidate=m, **pair(b, m)) for label, b, m in (
        ("fixed_vs_default", "cusparse", "compact"),
        ("adaptive_vs_global_fixed", fixed, V), ("adaptive_vs_default", "cusparse", V),
        ("vs_posthoc", best, V), ("vs_tail_cta", "tail_cta", V), ("vs_v6", "adaptive_v6", V),
        ("vs_scale_width", "scale_v7", V), ("vs_scale_width_reuse", "scale_budget_v7", V))}
    out["online_vs_fixed"] = {m: pair(fixed, m) for m in d.SCHEDULES}
    out["headroom"] = {key: gm(c[2][key] for c in cells) for key in cells[0][2]}
    return out


def score(folder):
    plan = json.loads((folder/"metadata7.json").read_text(encoding="utf8"))
    if plan != calibration(folder):
        raise ValueError("metadata freeze mismatch")
    table, fixed = Metadata(plan), plan["selected"]
    units = {m: i for i, group in enumerate(d.test_units()) for m in group}
    groups = defaultdict(list)
    for (name, k, n), trials, paths, shape, phase in old._blocks(folder, d.TEST, design=d):
        for m in d.FEATURES:
            if paths[m] != table.entry({"rows": shape[0]}, k, n, m):
                raise ValueError("inconsistent online rule: "+m)
        times = {m: median(t) for m, t in trials.items()}
        # The shared R6 headroom function takes the live and width traces by name.
        h = old.headroom(dict(trials, width_v6=trials["width_v7"], adaptive_v6=trials[V]),
                         d.candidates(k), d.prev.candidates(k), fixed)
        cell = times, units[name], h
        scope = d.prev.scope(k, n)
        groups[scope].append(cell)
        if scope == "primary":
            groups["regression" if phase in d.REGRESSION else "unseen"].append(cell)
            if phase not in d.REGRESSION:
                groups[phase].append(cell)
            if shape[0] >= 196608 and k >= 64 and n == 32:
                groups["heavy"].append(cell)
            if k != 128:
                groups["common_width"].append(cell)
    main = groups["primary"]
    expected = d.plan()["totals"]["evaluation"]["primary"]
    if len(main) != expected:
        raise ValueError("incomplete primary grid")
    best = next(iter(ranking([c[0] for c in main], d.FIXED)))
    results = {label: compare(rows, fixed, best) for label, rows in groups.items()}
    for label in d.TARGETS:
        r = results["primary"][label]
        r["verdict"] = d.prev.verdict(label, r["speedup"], r["lower"], r["matched"], expected)
    return dict(fixed=fixed, posthoc=best, groups=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    result = freeze(args.folder) if args.freeze else score(args.folder)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
