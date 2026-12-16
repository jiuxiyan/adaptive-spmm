"""Rebuild the scale*.csv tables for the frozen RTX 4060 R4 scale analysis.

Run with Python >=3.9. No GPU, third-party module or network required.
"""
import csv
import hashlib
import io
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import geometric_mean, median
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks" / "rtx4060"
OUT = ROOT / "docs" / "round4-audit"
R4 = BASE / "RTX4060_R4_20261215T180053Z-431"
R3 = BASE / "RTX4060_R3_20261215T101134Z-421"
HASH = {
    R4 / "cal_matrices.csv": "231729bb6cd338061c8892c4b16beb3bdb656f6420762a515b3e31c3860e95b4",
    R4 / "train_matrices.csv": "34b5279ca8e01802ea9d371c4defd2a3355cc1599e0882da35a4cbfe87caa5be",
    R4 / "tune_matrices.csv": "c36508480283d52ad172eabd020e1d80e53fd0af6347d559ab39e7ddb2c9f16a",
    R4 / "test_raw.csv": "45db8be226299aa2a5c5dc86a927a66bbed9dd1b667ddfcf860e754956b5ca57",
    R4 / "test_matrices.csv": "8ea9005c318ad2ffb49507b3d59bf74fbdaabc43f595af6a1151234b9e4190d9",
    R4 / "test_memory.csv": "f2b30129f21e2424f351b24f3d32cd0e9eb6d896b7571d5ea5854f06e13bedf2",
    R3 / "test_raw.csv": "48efbf3755d909bbe2bcce56dec7b9c17461917d9c348d70ed4cdadcc3e439d7",
    R3 / "test_matrices.csv": "80bb2fdd0dc1aff573bd7b4215ec7a23726b153c651ff190af8f5fad355f8798",
}
V, W, A, L, C, P = "adaptive_v4", "width_v4", "adaptive_v3", "cusparse", "csr", "packed_csr"
K, N = (4, 16, 32, 64, 128), (1, 8, 32)
PUBLIC = {"amazon0312", "web-NotreDame", "web-Google-in", "roadNet-PA"}


class Timing(NamedTuple):
    choice: str
    total: float
    prep: float
    call: float
    shares: tuple


def read(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if path in HASH and hashlib.sha256(data).hexdigest() != HASH[path]:
        raise ValueError(f"Unexpected input digest for {path}")
    return csv.DictReader(io.StringIO(data.decode("utf-8")))


def save(table, rows):
    with (OUT / f"scale_{table}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: f"{x:.7f}" if isinstance(x, float) else x for k, x in row.items()})


def timings(folder, names):
    raw = defaultdict(dict)
    for r in read(folder / "test_raw.csv"):
        key = (r["matrix"], int(r["k"]), int(r["N"]))
        g = raw[key, r["method"]]
        i = int(r["trial"])
        p, c, t = (float(r[f + "_ms"]) for f in ("prepare", "call", "total"))
        assert i not in g and 0 < min(p, c, t) and math.isclose(t, p + key[2] * c, abs_tol=1e-8)
        g[i] = (r["chosen"], t, p, c, p / t)
    methods = {m for _, m in raw}
    assert len(methods) == (22 if folder == R4 else 19)
    expected = set(product(names, (1,) + (K if folder == R4 else K[:-1]), N))
    assert set(raw) == set(product(expected, methods))
    data = defaultdict(dict)
    for (key, method), group in raw.items():
        assert group.keys() == set(range(9))
        chosen, total, prep, call, shares = zip(*group.values())
        assert len(set(chosen)) == 1
        data[key][method] = Timing(chosen[0], median(total), median(prep), median(call), shares)
    return data


def summary(scope, keys, data):
    runs = [data[key] for key in keys]

    def ratio(b, a=V, field="total"):
        return geometric_mean(getattr(r[b], field) / getattr(r[a], field) for r in runs)

    def wins(b, a=V, field="total"):
        return sum(getattr(r[b], field) > getattr(r[a], field) for r in runs)

    out = dict(scope=scope, matrices=len({key[0] for key in keys}), cases=len(keys),
               changed=sum(r[V].choice != r[W].choice for r in runs),
               prep_share=median(s for r in runs for s in r[V].shares),
               v4_call_vs_lib=ratio(L, V, "call"), call_wins=wins(L, V, "call"),
               v4_prep_vs_lib=ratio(L, V, "prep"), prep_wins=wins(L, V, "prep"))
    for method, label in [(L, "lib"), (W, "width"), (A, "v3"), (C, "csr"),
                          ("packed_cusparse", "packed_lib"), ("v4_no_new", "v4_no_new")]:
        out[f"v4_vs_{label}"] = ratio(method)
        out[f"wins_vs_{label}"] = wins(method)
        out[f"sum_ratio_vs_{label}"] = sum(r[method].total for r in runs) / sum(r[V].total for r in runs)
    out.update(csr_vs_lib=ratio(L, C), packed_csr_vs_lib=ratio(L, P),
               csr_call_vs_lib=ratio(L, C, "call"), packed_csr_call_vs_lib=ratio(L, P, "call"),
               csr_vs_packed_csr_prep=ratio(P, C, "prep"),
               csr_beats_v4=wins(V, C), v4_total_ms=sum(r[V].total for r in runs),
               replay_csr_N1_vs_lib=geometric_mean(r[L].total / r[C if key[2] == 1 else V].total
                                                   for r, key in zip(runs, keys)))
    return out


def main():
    mats = {r["matrix"]: r for r in read(R4 / "test_matrices.csv")}
    old = {r["matrix"]: r for r in read(R3 / "test_matrices.csv")}
    assert all(mats[x]["sha256"] == old[x]["sha256"] for x in old)
    big = sorted(set(mats) - set(old))
    million = [x for x in big if int(mats[x]["rows"]) >= 10**6]
    assert len(big) == 7 and len(million) == 2 and PUBLIC.issubset(big)
    tail = {x for x, m in mats.items() if float(m["longest"]) >= 256 and float(m["cv"]) >= 1.5}
    data, prior = timings(R4, mats), timings(R3, old)
    fit = [r for phase in ("cal", "train", "tune") for r in read(R4 / f"{phase}_matrices.csv")]
    high = [r for r in fit if int(r["rows"]) >= 196608]  # dispatch_v4.scale
    ceiling = {f: max(int(r[f]) for r in fit) for f in ("rows", "nnz")}
    coverage = []
    for name in big:
        row = mats[name]
        peers = [r["matrix"] for r in high if r["kind4"] == row["kind4"]]
        coverage.append(dict(matrix=name, rows=row["rows"], nnz=row["nnz"], kind4=row["kind4"],
                             same_kind_large_fit="+".join(peers), fit_total=len(fit), fit_large=len(high),
                             fit_max_rows=ceiling["rows"], fit_max_nnz=ceiling["nnz"],
                             rows_vs_fit_max=int(row["rows"])/ceiling["rows"],
                             nnz_vs_fit_max=int(row["nnz"])/ceiling["nnz"]))
    groups = {}

    def group(label, names, widths=K, counts=N):
        groups[label] = list(product(sorted(names), widths, counts))

    group("multi", mats)
    group("legacy", old, K[:-1])
    group("legacy_128", old, [128])
    group("old_all", old)
    group("old_tail", tail.intersection(old))
    group("large_tail", tail.intersection(big))
    group("large_other", set(big) - tail)
    group("large_single", big, [1])
    group("large_k4_64", big, K[:-1])
    for label, names in [("large", big), ("large_public", PUBLIC), ("large_synthetic", set(big) - PUBLIC),
                         ("million", million)] + [("matrix_" + x, [x]) for x in big]:
        group(label, names)
        for n in N:
            group(f"{label}_N{n}", names, K, [n])
    for k in K:
        group(f"large_k{k}", big, [k])
        for n in N:
            group(f"large_k{k}_N{n}", big, [k], [n])
    for changed in (False, True):
        groups["large_changed" if changed else "large_same"] = [
            i for i in groups["large"] if (data[i][V].choice != data[i][W].choice) == changed]
    stats = {s: summary(s, keys, data) for s, keys in groups.items()}
    checked = 0
    for r in read(R4 / "round4_operators.csv"):
        if r["scope"] in stats and r["candidate"] == V and r["metric"] == "total_ms" and r["baseline"] in (L,W,A):
            row = stats[r["scope"]]
            field = {L: "lib", W: "width", A: "v3"}[r["baseline"]]
            assert row["cases"] == int(r["matched"]) and row["wins_vs_" + field] == int(r["wins"])
            assert round(row["v4_vs_" + field], 6) == float(r["speedup"])
            checked += 1
    assert checked > 0
    cases = []
    for x, k, n in sorted(data):
        if x not in big and x not in tail:
            continue
        item = dict(matrix=x, k=k, N=n, rows=mats[x]["rows"], nnz=mats[x]["nnz"],
                    new=int(x in big), long_tail=int(x in tail))
        for tag, run, methods in [
            ("r4", data[x,k,n], [V,W,A,L,C,P,"balance","compact","split","v4_no_new"]),
            ("r3", prior.get((x,k,n)), [A,L,"split"])]:
            for method in methods:
                for field in ("choice", "total", "prep", "call"):
                    item[f"{tag}_{method}_{field}"] = getattr(run[method], field) if run else ""
        cases.append(item)
    mem = []
    for r in read(R4 / "test_memory.csv"):
        item = dict(matrix=r["matrix"], k=int(r["k"]), new=int(r["matrix"] in big))
        item.update({f + "_GiB": int(r[f]) / 2**30 for f in r if f not in ("matrix", "k")})
        mem.append(item)
    assert len(mem) == len(mats)*6 == len({(r["matrix"], r["k"]) for r in mem})
    OUT.mkdir(parents=True, exist_ok=True)
    save("coverage", coverage)
    save("summary", list(stats.values()))
    save("cases", cases)
    save("memory", mem)
    print(f"R4 {len(data)} cases, R3 {len(prior)}, {checked} official aggregate matches. Wrote {len(stats)} scopes.")


if __name__ == "__main__":
    main()
