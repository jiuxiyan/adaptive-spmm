"""R7 prospective grids. This module never launches CUDA or downloads a matrix."""
import argparse
import json
from itertools import product
from . import round6_design as prev, round7_synthetic as synth

TARGETS, REPEATS, EVENTS = prev.TARGETS, prev.REPEATS, prev.EVENTS
PRIMARY_N, COUNTS, WIDTHS = prev.PRIMARY_N, prev.COUNTS, prev.WIDTHS
CAL = dict(prev.CAL, fit7=len(synth.FIT))
REGRESSION = dict(prev.TEST)
TEST = dict(REGRESSION, hold7=len(synth.HOLD), public7=2)
XL = ("Freescale2", "wikipedia-20061104")
REPEAT_PAIR = ("adaptive_v7", "v7_repeat")
NEW = ("stream7", "split_tail7")
WIDE_NEW = ("wide7", "bucket7")
BASE = prev.BASE + NEW
WIDE = prev.WIDE + NEW + WIDE_NEW
FIXED = tuple(m for m in BASE if m != "packed_cusparse")
FEATURES = {
    "scale_only_v7": ("scale",), "width_v7": ("k",), "reuse_only_v7": ("N",),
    "scale_v7": ("scale", "k"), "scale_reuse_v7": ("scale", "N"),
    "budget_v7": ("k", "N"), "scale_budget_v7": ("scale", "k", "N")
}
SCHEDULES = (*FEATURES, "adaptive_v7", "v7_repeat", "v7_no_new", "v7_no_tail",
             "v7_no_locality", "v7_no_library", "v7_always_probe", "adaptive_v6")


def inventory(phase):
    if phase in ("fit7", "hold7"):
        return tuple(s.name for s in (synth.FIT if phase == "fit7" else synth.HOLD))
    return XL if phase == "public7" else prev.inventory(phase)


def calibration_units():
    return prev.calibration_units() + synth.units(synth.FIT)


def test_units():
    return prev.test_units() + synth.units(synth.HOLD) + tuple((m,) for m in XL)


def candidates(k, method="adaptive_v7"):
    if k not in WIDTHS["base"] + WIDTHS["wide"] or method not in SCHEDULES:
        raise ValueError("unknown width or schedule")
    if method in ("adaptive_v6", "v7_no_new"):
        return prev.candidates(k)
    if method in FEATURES and "k" not in FEATURES[method]:
        return BASE
    pool = WIDE if k in WIDTHS["wide"] else BASE
    if method == "v7_no_library":
        return tuple(m for m in pool if m != "packed_cusparse")
    return pool


def phase_spec(phase, block):
    if phase not in (*CAL, *TEST):
        raise ValueError(phase)
    xl = phase == "public7"
    widths = ({"base": (4, 16, 32), "wide": (64,), "stress": (128,)}
              if xl else WIDTHS)[block]
    counts = PRIMARY_N if xl else COUNTS
    schedules = SCHEDULES if phase in TEST else ()
    fixed = candidates(widths[0])
    if schedules:
        fixed += prev.old.CONTROLS + (() if block == "base" else ("union2",))
    methods = fixed + schedules
    names = inventory(phase)
    cells = len(names)*len(widths)
    return dict(phase=f"{phase}_{block}", matrices=len(names), names=names, widths=widths,
                counts=counts, methods=methods, adaptive=schedules, rounds=REPEATS,
                raw=cells*len(counts)*REPEATS*len(methods), events=cells*len(fixed),
                primary=0 if phase in CAL or block == "stress" else
                sum(prev.scope(k, n) == "primary" for k, n in product(widths, counts))*len(names))


def identities():
    from . import round7_inputs as large
    raw = json.loads(large.MANIFEST.read_text(encoding="utf8"))
    if tuple(r["matrix"] for r in raw) != XL or large.NAMES != XL:
        raise ValueError("incorrect public7 inventory")
    locked = prev.identities()
    locked.update({m: r["sha256"] for m, r in synth.manifest().items()})
    locked.update({r["matrix"]: r["sha256"] for r in raw})
    return locked


def plan():
    locked = identities()
    names = [m for p in (*CAL, *TEST) for m in inventory(p)]
    cal, test = calibration_units(), test_units()
    if (len(names) != len(set(names)) or set(names) != set(locked)
            or len(locked) != len(set(locked.values()))
            or any(sorted(x for group in units for x in group) !=
                   sorted(m for p in phases for m in inventory(p))
                   for units, phases in ((cal, CAL), (test, TEST)))):
        raise ValueError("input identity or grouping mismatch")
    specs = [phase_spec(p, b) for p in (*CAL, *TEST) for b in WIDTHS]
    totals = {}
    for label, phases in (("calibration", CAL), ("regression", REGRESSION),
                          ("synthetic", ("hold7",)), ("large", ("public7",)), ("evaluation", TEST)):
        items = [phase_spec(p, b) for p in phases for b in WIDTHS]
        totals[label] = dict(matrices=sum(len(inventory(p)) for p in phases),
                             **{k: sum(s[k] for s in items) for k in ("raw", "events", "primary")})
    return dict(status="planned_only", targets=TARGETS, calibration_units=cal, test_units=test,
                fixed_pool=FIXED, schedules=SCHEDULES, events=EVENTS, phases=specs,
                totals=totals, separate_stress=phase_spec("public7", "stress"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    data = plan()
    if not parser.parse_args().full:
        for k in ("calibration_units", "test_units", "fixed_pool", "schedules"):
            data[k] = len(data[k])
        data.pop("phases")
        data["separate_stress"] = {k: data["separate_stress"][k] for k in ("raw", "events")}
    print(json.dumps(data, indent=2))
