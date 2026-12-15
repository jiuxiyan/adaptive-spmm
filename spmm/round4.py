"""R4: a 31-input study with a separate large-matrix cohort up to 1.09 million rows."""
from itertools import chain, islice, product
import json
import time
from scipy import sparse

from . import application, bounded, check_projection, datasets, dispatch_v3 as d3
from . import dispatch_v4 as d4, large_inputs, round2, round3
from .cpu_backend import analyze, canonical

THIRD=round2.ROOT/'benchmarks/rtx4060/RTX4060_R3_20261215T101134Z-421'
LEGACY=round3.TEST_NAMES
TEST_NAMES=LEGACY + large_inputs.NAMES
ROUNDS, DIAG_ROUNDS = 9, 3
WIDTHS=round3.WIDTHS+(128,)
REUSE, RHS, HINT = round3.REUSE, round3.RHS, round3.HINT
EVENTS=(8,3,16)
POOL=d4.POOL
FIXED=POOL+('cusparse','cusparse2','split','ge_crc','spmv')
ADAPTIVE=('width_v3','adaptive_v3')+d4.MODES
TEST=FIXED+ADAPTIVE
LS=('svd','hybrid','guarded')
BACKENDS=('cusparse','adaptive_v3','width_v4','adaptive_v4')
SOLVERS=tuple(m+':'+ls for m,ls in product(BACKENDS,LS))
BIG_SYSTEM='screened_upwind_448'
SYSTEMS=round3.SYSTEMS+(BIG_SYSTEM,)
BIG_SHA='7f1a38d86972956a2b1aa5c59986c4f588786db9eccd8d99b0d4789a9989edb7'


def settings(smoke):
    return ((4,128),(8,),3,(2,1,4)) if smoke else (WIDTHS,REUSE,ROUNDS,EVENTS)


def design(smoke):
    return [('cal',d4.FAMILIES,POOL),
            ('train',d4.EXTRA[:2] if smoke else d4.EXTRA,POOL),
            ('tune',d4.FIT[:2] if smoke else d4.FIT,POOL),
            ('test',LEGACY[:3] if smoke else TEST_NAMES,TEST)]


def systems(smoke):
    yield from application.problems(not smoke)
    if not smoke:
        A=canonical(datasets.grid(448)+2*sparse.eye(448**2))
        yield BIG_SYSTEM,A,'jacobi'


def inputs(phase,smoke):
    if phase=='cal':
        return datasets.calibration()
    if phase in ('train','tune'):
        data=d3.extra_calibration() if phase=='train' else d4.extra_inputs()
        return islice(data,2) if smoke else data
    if phase!='test':
        raise ValueError(phase)
    return round3.inputs(True) if smoke else chain(round3.inputs(False),large_inputs.large_inputs())


def plans(folder):
    v3=d3.calibrated(folder)
    tables=d4.tables(folder)
    spec=dict(v3=v3.manifest(),v4=tables['adaptive_v4'].manifest(),
              custom=tables['v4_custom'].manifest(),no_new=tables['v4_no_new'].manifest())
    return v3,tables,spec


def run(backend,folder,smoke=False):
    if backend.name!='cuda':
        raise ValueError('R4 requires an NVIDIA GPU')
    folder.mkdir(parents=True,exist_ok=False)
    widths,counts,rounds,events=settings(smoke)
    start=time.perf_counter()
    for phase,expected,methods in design(smoke):
        if phase=='test':
            # The two generations share the first twelve calibration inputs.
            # Only V4 sees the additional independent scale references.
            backend.v3,backend.v4_tables,manifest=plans(folder)
            round2.dump(folder/'routes.json',dict(calibration_wall_seconds=time.perf_counter()-start,
                                                  **manifest))
        bounded.run(backend,folder,phase,rounds,widths,counts,phase=='test' and not smoke,
                    methods,inputs(phase,smoke),events,ADAPTIVE if phase=='test' else (),
                    extra_features=d4.features)
    problems=list(systems(smoke))
    round2.measure_solvers(backend,folder,problems,(4,) if smoke else RHS,SOLVERS,
                           1 if smoke else ROUNDS,1 if smoke else DIAG_ROUNDS)
    info=json.loads((folder/'solve_run.json').read_text())
    info['features']={name:dict(nnz=A.nnz,rows=A.shape[0],**analyze(A),**d4.features(A))
                      for name,A,pc in problems}
    round2.dump(folder/'solve_run.json',info)
    if not smoke:
        for mode in LS:
            check_projection.validate(backend,folder,method='adaptive_v4',ls_mode=mode,
                                      output='projection_'+mode+'.csv')
    from .round4_report import summarize
    summarize(folder)
