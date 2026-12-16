"""Recalculate the multi-RHS route analysis for the archived R4 run.

Run from any directory with Python 3.9+, NumPy and SciPy. Reads CPU-side CSV data only.
No changes to routing tables, dispatch code or benchmark data.
"""
import csv
import hashlib
import sys
from math import log
from statistics import fmean, median
from collections import defaultdict
from itertools import product
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/rtx4060/RTX4060_R4_20261215T180053Z-431"
OUT = ROOT / "docs/round4-audit"
POOL = ("csr", "csr4", "warp_row", "packed_csr", "packed_csr4", "tile", "stripe",
        "balance", "compact", "packed_cusparse")
WIDTH, BUDGET, V4 = "width_v4", "budget_v4", "adaptive_v4"
V3, CUSTOM, NO_NEW = "adaptive_v3", "v4_custom", "v4_no_new"
METHODS = POOL + (WIDTH, BUDGET, V4, V3, CUSTOM, NO_NEW, "cusparse")
INDEX = {v: i for i, v in enumerate(METHODS)}
WIDTHS, HORIZONS = (4, 16, 32, 64, 128), (1, 8, 32)


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def export(name, rows):
    with (OUT / ("route_" + name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9f}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def case(row):
    return row["matrix"], int(row["k"]), int(row["N"])


def load(phases, methods):
    meta, routes, timings = {}, {}, defaultdict(dict)
    for phase in phases:
        for r in read(phase + "_matrices"):
            assert r["matrix"] not in meta
            meta[r["matrix"]] = r
        for r in read(phase + "_raw"):
            key, m, trial = case(r), r["method"], int(r["trial"])
            if key[1] == 1 or m not in methods:
                continue
            assert routes.setdefault((key, m), r["chosen"]) == r["chosen"]
            assert r["chosen"] in POOL or m == "cusparse"
            assert m not in POOL or r["chosen"] == m
            assert trial not in timings[key, m]
            timings[key, m][trial] = float(r["total_ms"])
    keys = sorted(product(meta, WIDTHS, HORIZONS))
    assert set(timings) == set(product(keys, methods))
    assert all(set(v) == set(range(9)) for v in timings.values())
    times = np.array([[[timings[k, m][i] for i in range(9)] for m in methods] for k in keys])
    assert (times > 0).all() and np.isfinite(times).all()
    chosen = {m: np.array([routes[k, m] for k in keys]) for m in methods}
    features = []
    for matrix, k, n in keys:
        row = meta[matrix]
        tail = float(row["longest"]) >= 256 and float(row["cv"]) >= 1.5
        features.append([k, n, int(row["rows"]) >= 196608, tail])
    return keys, meta, times, chosen, np.array(features)


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


@lru_cache(maxsize=16)
def weights(n):
    return np.random.default_rng(4060).multinomial(n, [1.0 / n] * n, size=20000)


def uncertainty(logs, matrices):
    """Same cluster bootstrap as R4. All main-scope matrices contribute 15 cases."""
    means = np.stack([logs[matrices == m].mean(axis=0) for m in sorted(set(matrices))])
    assert np.allclose(logs.mean(axis=0), means.mean(axis=0))
    # Explicit sum avoids platform BLAS differences for narrow integer/float products.
    values = np.einsum("ij,j...->i...", weights(len(means)), means) / len(means)
    return np.percentile(np.exp(values), [2.5, 97.5], axis=0)


def groups(features):
    k, n, large, tail = features.T
    scopes = {"multi": k > 0, "tail": tail == 1, "non_tail": tail == 0, "large": large == 1,
            "prior24": large == 0, **{f"k{i}": k == i for i in WIDTHS},
            **{f"N{i}": n == i for i in HORIZONS},
            **{f"large_N{i}": (large == 1) & (n == i) for i in HORIZONS},
            "k32_64_N32_tail": np.isin(k, [32, 64]) & (n == 32) & (tail == 1),
            "k32_64_N32_non_tail": np.isin(k, [32, 64]) & (n == 32) & (tail == 0)}


    for t, desc in enumerate(("non_tail", "tail")):
        mask = (large == 1) & (tail == t)
        scopes["large_" + desc] = mask
        for i in HORIZONS:
            scopes[f"large_{desc}_N{i}"] = mask & (n == i)
    return scopes


def decompose(keys, meta, times, paths, features):
    med = np.median(times, axis=2)
    ix = np.arange(len(keys))
    fixed = {m: med[ix, [INDEX[route] for route in paths[m]]] for m in METHODS if m != "cusparse"}
    rows, details = [], []
    archived = {(r["baseline"], r["candidate"]): r for r in read("round4_operators")
                if r["scope"] == "multi" and r["metric"] == "total_ms"}
    for a, b in [(WIDTH, BUDGET), (BUDGET, V4), (WIDTH, V4), (V3, V4),
                 (NO_NEW, V4), (CUSTOM, V4), ("tile", V4), ("csr", V4), ("csr4", V4)]:
        ratios = med[:, INDEX[a]] / med[:, INDEX[b]]
        proxy = fixed[a] / fixed[b]
        paired = times[:, INDEX[a]] / times[:, INDEX[b]]
        losses = (paired < 1).sum(axis=1)
        diff = paths[a] != paths[b]
        if (a, b) in archived:
            r = archived[a, b]
            assert abs(gm(ratios) - float(r["speedup"])) < 5.1e-7
            assert int(r["wins"]) == (ratios > 1).sum()
            bounds = uncertainty(np.log(ratios), np.array([k[0] for k in keys]))
            np.testing.assert_allclose(bounds, [float(r["ci_low"]), float(r["ci_high"])], atol=5.1e-7)
        for i, (name, k, n) in enumerate(keys):
            details.append(dict(matrix=name, k=k, N=n, kind=meta[name]["kind4"],
                                large=features[i, 2], tail=features[i, 3], baseline=a, candidate=b,
                                before=paths[a][i], after=paths[b][i], change=int(diff[i]),
                                baseline_ms=med[i, INDEX[a]], candidate_ms=med[i, INDEX[b]],
                                speedup=ratios[i], fixed_speedup=proxy[i], slower_rounds=losses[i],
                                paired_min=paired[i].min(), paired_max=paired[i].max()))
        for name, scope in groups(features).items():
            masks = {"all": scope, "same": scope & ~diff, "switch": scope & diff}
            for x, y in sorted(set(zip(paths[a][scope], paths[b][scope]))):
                masks[x + "->" + y] = scope & (paths[a] == x) & (paths[b] == y)
            for mode, mask in masks.items():
                if not mask.any():
                    continue
                rows.append(dict(baseline=a, candidate=b, scope=name, routes=mode, cases=mask.sum(),
                                 wins=(ratios[mask] > 1).sum(), losses_all9=(losses[mask] == 9).sum(),
                                 speedup=gm(ratios[mask]), fixed_speedup=gm(proxy[mask]),
                                 log_share=float(np.log(ratios[mask]).sum() / len(keys))))
    export("pairs", details)
    export("groups", rows)

def route_build(keys, meta, times, paths, features):
    """Replay V4 fitting steps on independent calibration inputs. No tuning."""
    # Import the benchmark's exact cost estimator without requiring CuPy or the GPU.
    sys.path.insert(0, str(ROOT))
    from spmm.dispatch_v4 import POOL as ARCHIVE_POOL, calibration, fit_costs, kind_of, scale
    assert ARCHIVE_POOL == POOL
    source = calibration(DATA)
    costs = {(k, n): {name: fit_costs(raw, events, n, POOL)
                      for name, (raw, events, _, _) in source[k].items()}
             for k in WIDTHS for n in HORIZONS}
    rows, stats = [], []
    stages = ("local_raw", "local_fit", "with_prior", "with_margin")
    for (matrix, k, n) in keys:
        key = (matrix, k, n)
        r = meta[matrix]
        tag, size = kind_of(r), scale(int(r["rows"]))
        assert tag == r["kind4"]
        pool = source[k]
        group = [m for m in pool if pool[m][2] == tag]
        local = [m for m in group if pool[m][3] == size] or group
        raw = {m: fmean(log(median(p + n * c for p, c in pool[g][0][m][n])) for g in local)
               for m in POOL}
        fit = {m: fmean(costs[k, n][g][m] for g in local) for m in POOL}
        prior = {m: fmean(costs[k, n][g][m] for g in pool) for m in POOL}
        weight = 0.94 if tag in ("tail", "extreme") else 0.85
        target = {m: weight * fit[m] + (1 - weight) * prior[m] for m in POOL}
        margin = 0.08 if tag == "small" else 0.03 if tag in ("tail", "extreme") else 0.05
        budget = paths[BUDGET][len(rows)]
        winner = min(target, key=target.get)
        chosen = winner if target[winner] < target[budget] + log(1 - margin) else budget
        assert chosen == paths[V4][len(rows)], key
        rows.append(dict(matrix=matrix, k=k, N=n, kind=tag, scale=size, calibrators="+".join(local),
                         budget=budget, local_raw=min(raw, key=raw.get), local_fit=min(fit, key=fit.get),
                         with_prior=winner, with_margin=chosen, prior_weight=1 - weight, margin=margin,
                         predicted_saving=1 - np.exp(target[winner] - target[budget])))
    selections = np.array([[r[s] for r in rows] for s in stages])
    med = np.median(times, axis=2)
    predicted_costs = np.stack([med[np.arange(len(keys)), [INDEX[m] for m in sel]] for sel in selections])
    for name, mask in groups(features).items():
        for i, stage in enumerate(stages):
            routes = selections[i, mask]
            stats.append(dict(scope=name, stage=stage, cases=mask.sum(),
                              switches_from_previous=(routes != selections[i - 1, mask]).sum() if i else "",
                              direct=np.isin(routes, POOL[:3]).sum(), csr4=(routes == "csr4").sum(),
                              V4fixed_over_stage=gm(predicted_costs[-1, mask] / predicted_costs[i, mask])))
    export("stages", rows)
    export("stage_summary", stats)


def transfer(keys, features):
    """Compare the same CUDA function under plain and packed CSR planning."""
    ix = {key: i for i, key in enumerate(keys)}
    methods = ("packed_csr4", "csr4", "packed_csr", "csr")
    metrics = ("prepare_ms", "call_ms", "total_ms")
    samples = np.full((len(keys), len(methods), 9, 3), np.nan)
    for row in read("test_raw"):
        key = case(row)
        if key in ix and row["method"] in methods:
            index = ix[key], methods.index(row["method"]), int(row["trial"])
            samples[index] = [float(row[m]) for m in metrics]
    assert (samples > 0).all() and np.isfinite(samples).all()
    costs = np.median(samples, axis=2)
    rows = []
    for i, j in [(0, 1), (2, 3), (3, 1)]:
        for tag in range(2):
            for tail in range(2):
                for n in HORIZONS:
                    mask = (features[:, 2] == tag) & (features[:, 3] == tail) & (features[:, 1] == n)
                    ratios = costs[mask, i] / costs[mask, j]
                    rows.append(dict(baseline=methods[i], candidate=methods[j], large=tag, tail=tail,
                                     N=n, cases=mask.sum(), prepare_ratio=gm(ratios[:, 0]),
                                     call_ratio=gm(ratios[:, 1]), total_ratio=gm(ratios[:, 2])))
    export("transfer", rows)


# Empty tuple = one fixed kernel, other tuples are column indices of the four features.
RULES = {"fixed": (), "k": (0,), "k_N": (0, 1), "tail": (3,), "k_tail": (0, 3),
         "large_tail": (2, 3), "N_large_tail": (1, 2, 3), "k_N_large_tail": (0, 1, 2, 3)}


def choose(train, train_features, features, columns, exclude=None):
    """Minimize geometric mean time in each cell. Exclude all data of the held matrix."""
    groups_ = defaultdict(list)
    for i, row in enumerate(train_features[:, columns]):
        groups_[tuple(row)].append(i)
    selected, sizes = [], []
    for i, row in enumerate(features[:, columns]):
        indices = groups_[tuple(row)]
        if exclude is not None:
            indices = [j for j in indices if exclude[i] != exclude[j]]
        assert indices
        selected.append(np.log(train[indices]).mean(axis=0).argmin())
        sizes.append(len(indices))
    return np.array(selected), min(sizes)


def alternatives(keys, times, paths, features):
    calkeys, _, cal, _, calfeatures = load(("cal", "train", "tune"), POOL)
    matrices = np.array([key[0] for key in keys])
    assert not set(x[0] for x in calkeys).intersection(matrices)
    assert len(calkeys) == 300
    ix, count = np.arange(len(keys)), len(POOL)
    med = np.median(times, axis=2)
    train_cal = np.median(cal, axis=2)
    archived = {case(r): r for r in read("selection") if int(r["k"]) > 1}
    results, choices, bymatrix = [], [], []
    actual = np.array([INDEX[m] for m in paths[V4]])
    folds = np.arange(9) % 3

    def score(protocol, policy, selections, test_sets, cell_size):
        # Orient all columns as baseline time / rule time, using identical held folds.
        selections = np.stack(selections)
        scores = []
        for selected, test in zip(selections, test_sets):
            candidate = test[ix, selected]
            baseline = np.stack([test[:, INDEX[m]] for m in (WIDTH, V4, "cusparse")]
                                + [test[ix, actual]], axis=1)
            scores.append(baseline / candidate[:, None])
        scores = np.exp(np.log(np.stack(scores)).mean(axis=0))
        for i, (matrix, k, n) in enumerate(keys):
            chosen = "+".join(POOL[j] for j in selections[:, i])
            choices.append(dict(protocol=protocol, rule=policy, matrix=matrix, k=k, N=n,
                                selected=chosen, width_over_rule=scores[i, 0],
                                V4_over_rule=scores[i, 1], cusparse_over_rule=scores[i, 2],
                                V4fixed_over_rule=scores[i, 3]))
            if policy == "case":
                col = "hindsight" if protocol == "in_sample" else "crossfit"
                assert chosen == archived[keys[i]][col + ("_kernel" if col == "hindsight" else "_kernels")]
                assert abs(scores[i, 0] - float(archived[keys[i]]["width_over_" + col])) < 5.1e-7
        bounds = uncertainty(np.log(scores), matrices) if protocol == "independent_cal" else None
        for matrix in sorted(set(matrices)):
            m = matrices == matrix
            bymatrix.append(dict(protocol=protocol, rule=policy, matrix=matrix, cases=m.sum(),
                                 width_over_rule=gm(scores[m, 0]), V4_over_rule=gm(scores[m, 1]),
                                 cusparse_over_rule=gm(scores[m, 2]), V4fixed_over_rule=gm(scores[m, 3])))
        for name, mask in groups(features).items():
            s = scores[mask]
            ci = bounds if name == "multi" and bounds is not None else [[""] * 4] * 2
            results.append(dict(protocol=protocol, rule=policy, scope=name, cases=mask.sum(),
                                min_fit_cases=cell_size, switches=(selections[:, mask] != actual[mask]).sum(),
                                folds=len(test_sets), width_over_rule=gm(s[:, 0]), V4_over_rule=gm(s[:, 1]),
                                cusparse_over_rule=gm(s[:, 2]), V4fixed_over_rule=gm(s[:, 3]),
                                V4fixed_ci_low=ci[0][3], V4fixed_ci_high=ci[1][3]))

    for name, columns in RULES.items():
        for protocol, train, train_features in (("independent_cal", train_cal, calfeatures),
                                                 ("in_sample", med[:, :count], features)):
            selected, minimum = choose(train, train_features, features, columns)
            score(protocol, name, [selected], [med], minimum)
        selected, testsets, sizes = [], [], []
        for fold in range(3):
            train = np.median(times[:, :count, folds != fold], axis=2)
            routes, minimum = choose(train, features, features, columns, matrices)
            selected.append(routes)
            sizes.append(minimum)
            testsets.append(np.median(times[:, :, folds == fold], axis=2))
        score("leave_matrix_and_fold_out", name, selected, testsets, min(sizes))
    score("in_sample", "case", [med[:, :count].argmin(axis=1)], [med], 1)
    crossfit = [np.median(times[:, :count, folds != f], axis=2).argmin(axis=1) for f in range(3)]
    score("same_case_crossfit", "case", crossfit, testsets, 1)
    for n, method in enumerate(POOL):
        score("fixed", method, [np.full(len(keys), n)], [med], 0)
    large_regular = (features[:, 2] == 1) & (features[:, 3] == 0)
    no_tail_balance = ((features[:, 3] == 0) & np.isin(features[:, 0], [32, 64])
                       & (features[:, 1] == 32) & (paths[V4] == "balance"))
    for policy, mask, replacement in (("large_non_tail_csr4", large_regular, "csr4"),
                                      ("non_tail_balance_to_compact", no_tail_balance, "compact")):
        score("posthoc_patch", policy, [np.where(mask, INDEX[replacement], actual)], [med], 0)
    export("matrix", bymatrix)
    export("baselines", results)
    export("selections", choices)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    checks = {"test_raw.csv": "45db8be226299aa2a5c5dc86a927a66bbed9dd1b667ddfcf860e754956b5ca57",
              "test_matrices.csv": "8ea9005c318ad2ffb49507b3d59bf74fbdaabc43f595af6a1151234b9e4190d9"}
    for name, digest in checks.items():
        assert hashlib.sha256((DATA / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == digest
    keys, meta, times, paths, features = load(("test",), METHODS)
    assert len(keys) == 465 and features[:, 2].sum() == features[:, 3].sum() == 105
    decompose(keys, meta, times, paths, features)
    route_build(keys, meta, times, paths, features)
    transfer(keys, features)
    alternatives(keys, times, paths, features)
    print("Verified all 465 multi-RHS cases against R4 selection.csv and archived aggregates.")


if __name__ == "__main__":
    main()
