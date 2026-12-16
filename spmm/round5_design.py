"""R5 prospective grid, not an implementation or performance result."""
from itertools import product
import json

from .round5_inputs import FIT, HOLD, SOLVE, R4_COUNTS

REPEATS = 9
REUSE = (1, 8, 32)
BUCKETS = (1, 8, 16, 32)
WIDTHS = {"base": (1, 4, 16, 32), "wide": (64, 128)}
EVENTS = (8, 3, 16)
V4 = ("csr", "csr4", "warp_row", "packed_csr", "packed_csr4", "tile",
      "stripe", "balance", "compact", "packed_cusparse")
# R5b. The three first-column-order paths were added after the stage 1 audit of
# the calibration records: the original pool was bound by one traffic pattern,
# so its oracle over width_v5 was only 1.12x. sorted_* revisit rows in
# first-column order on the device and keep every output row in place.
BASE = V4 + ("direct_tile", "direct_compact", "sorted_tile", "sorted_compact")
WIDE = ("direct_wide", "packed_wide", "union4", "sorted_wide")
CONTROLS = ("cusparse", "cusparse2", "split", "ge_crc", "spmv")
WIDE_CONTROLS = ("direct_vec", "union2")
# adaptive_v5 is the schedule chosen on calibration validation (R5b); v5_initial
# keeps the rule of the original plan for the ablation. v5_no_* and v5_oldprior
# stay with the original rule family.
SCHEDULES = ("width_v4", "adaptive_v4", "width_v5", "budget_v5", "adaptive_v5",
             "simple_v5", "v5_initial", "v5_conservative", "v5_knn", "v5_trees",
             "v5_no_transfer", "v5_no_wide", "v5_custom", "v5_oldprior")
CAL = {s:R4_COUNTS[s] for s in ("cal", "train", "tune")}
CAL["fit5"] = len(FIT)
TEST = {"test": R4_COUNTS["test"], "hold5": len(HOLD)}
SYSTEMS = ("screened_upwind", "coupled4", "shifted_bcsstk17", "sherman3",
           "screened_upwind_448", SOLVE.name)
RHS = (1, 4, 16, 32)
BACKENDS = ("cusparse", "adaptive_v4", "width_v5", "adaptive_v5")
LS = ("svd", "hybrid", "guarded")
SOLVERS = tuple(f"{m}:{ls}" for m, ls in product(BACKENDS, LS))


def candidates(k, schedule="adaptive_v5"):
    """Legal table before excluding incomplete calibration coverage."""
    if schedule not in SCHEDULES or not any(k in w for w in WIDTHS.values()):
        raise ValueError("unsupported schedule or width")
    if schedule in ("width_v4", "adaptive_v4"):
        return V4
    if schedule == "simple_v5":
        return ("balance", "csr4", "tile")
    pool = BASE + (WIDE if k in WIDTHS["wide"] else ())
    if schedule == "v5_no_wide":
        return BASE
    if schedule == "v5_no_transfer":
        # Revert every direct-upload variant; historical direct CSR stays.
        return tuple(m for m in pool if m not in ("direct_tile", "direct_compact", "direct_wide",
                                                  "sorted_tile", "sorted_compact", "sorted_wide"))
    if schedule == "v5_custom":
        return tuple(m for m in pool if m != "packed_cusparse")
    return pool


def phase_spec(phase, block):
    """One rectangle per call to bounded.run. Width extensions never masquerade as fallbacks."""
    widths = WIDTHS[block]
    fixed = candidates(widths[0])
    if phase in CAL:
        count, adaptive = CAL[phase], ()
    elif phase in TEST:
        count, adaptive = TEST[phase], SCHEDULES
        fixed += CONTROLS + (WIDE_CONTROLS if block == "wide" else ())
    else:
        raise ValueError("unknown phase")
    return dict(phase=phase+"_"+block, matrices=count, widths=widths, methods=fixed+adaptive,
                adaptive=adaptive, raw=count*len(widths)*len(fixed+adaptive)*len(REUSE)*REPEATS,
                events=count*len(widths)*len(fixed))


def plan():
    specs = [phase_spec(p,b) for p in (*CAL,*TEST) for b in WIDTHS]
    solves = len(SYSTEMS)*len(RHS)*len(SOLVERS)
    return dict(status="planned_only", rounds=REPEATS, counts=REUSE, event_protocol=EVENTS,
                phases=specs, systems=SYSTEMS, rhs=RHS, solvers=SOLVERS,
                solver_raw=solves*REPEATS, solver_diagnostics=solves*3,
                single_step=3*15, rank_stress=3*3*2)


if __name__ == "__main__":
    print(json.dumps(plan(),indent=2))
