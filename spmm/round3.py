"""RTX 4060 R3. Device diagnostics, plan-level tests and application are separate."""
from itertools import chain, product, islice
import json
import time
from . import datasets, dispatch_v2, dispatch_v3 as d, experiment, holdout, holdout3, resident
from . import application, check_projection, round2

SECOND = round2.ROOT/'benchmarks/rtx4060/RTX4060_R2_20261215T032522Z-418'
LEGACY = round2.ORIGINAL + holdout.NAMES
TEST_NAMES = LEGACY + holdout3.NAMES
WIDTHS, REUSE, RHS = round2.WIDTHS, round2.REUSE, round2.RHS
ROUNDS, DIAG_ROUNDS = 9, 3
EVENTS = (8, 5, 64)
CAL = round2.CAL + d.PACKED + ('packed_cusparse',)
TRAIN = d.POOL
# Keep the most informative previous baselines. SELL/BSR remain in V2
# calibration and available to V2, but avoid converting all 24 on every trial.
FIXED = tuple(m for m in CAL if m not in ('sell','bsr'))
TEST = FIXED + ('adaptive_v2','width_only') + d.MODES
LS = ('svd','qr','hybrid')
BACKENDS = ('cusparse','adaptive_v2','width_v3','adaptive_v3')
SOLVERS = tuple(a+':'+b for a,b in product(BACKENDS, LS))
SYSTEMS, HINT = round2.SYSTEMS, round2.HINT
NO_NEW = d.DIRECT + ('packed_csr','packed_csr4')


def tables(folder):
    return dispatch_v2.calibrated(folder), d.calibrated(folder), d.calibrated(folder, candidates=NO_NEW)


def inputs(smoke):
    if smoke:
        return datasets.tests(False)
    return chain(datasets.tests(), holdout.holdout(), holdout3.holdout())


def run(backend, folder, smoke=False):
    if backend.name != 'cuda':
        raise ValueError('NVIDIA CUDA required')
    folder.mkdir(parents=True, exist_ok=False)
    widths, counts, rounds, events = ((4,64),(8,),3,(2,1,4)) if smoke else (WIDTHS,REUSE,ROUNDS,EVENTS)
    settings = dict(rounds=rounds, widths=widths, counts=counts, event_protocol=events)
    start = time.perf_counter()
    experiment.run(backend, folder, 'cal', public=False, methods=CAL, **settings)
    extra = d.extra_calibration()
    experiment.run(backend, folder, 'train', public=False, methods=TRAIN,
                   inputs=islice(extra,2) if smoke else extra, **settings)
    backend.routes, backend.v3, backend.v3_legacy = tables(folder)
    round2.dump(folder/'routes.json',dict(calibration_wall_seconds=time.perf_counter()-start,
        v2=backend.routes.manifest(), v3=backend.v3.manifest(), no_new=backend.v3_legacy.manifest()))
    # Freeze all decisions before touching any timing from the evaluation.
    experiment.run(backend, folder, 'test', public=not smoke, methods=TEST, inputs=inputs(smoke), **settings)
    systems=list(application.problems(not smoke))
    round2.measure_solvers(backend,folder,systems,
                           (4,) if smoke else RHS,SOLVERS,1 if smoke else ROUNDS,
                           1 if smoke else DIAG_ROUNDS)
    # Record solver-specific features outside timed regions; grid sizes
    # differ from the operator evaluation even when a name is similar.
    spec=json.loads((folder/'solve_run.json').read_text())
    spec['features']={name:dict(nnz=A.nnz,rows=A.shape[0],**experiment.analyze(A))
                      for name,A,pc in systems}
    round2.dump(folder/'solve_run.json',spec)
    if not smoke:
        for mode in LS:
            check_projection.validate(backend,folder,method='adaptive_v3',ls_mode=mode,
                                      output='projection_'+mode+'.csv')
    resident.measure(folder, inputs(smoke), widths, smoke)
    from .round3_report import summarize
    summarize(folder)
