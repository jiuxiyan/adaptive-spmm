"""Run the full R7 protocol on the 4060 only. Never modify Git or upload results.

Usage: python3 execute_round7.py [--smoke-only]
The campaign runs the whole test suite, a smoke run with the negative
acceptance tests, the input downloads and shape checks, then the formal run
from a clean source state. The formal status is review when any input
changed, any regular or stress cell was skipped, any solve failed, the source
state was unclean, or the monotonic clock deviated beyond two percent.
"""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback

from execute_4060 import ROOT,device_info,revision,source_digest
from execute_round2 import source_state as previous
from spmm import round7_report, round7_verify
from spmm.round7 import read_clocksource, run
from spmm.round2 import dump
from verify import invariant

# Run without arguments before the calibration; they finish the downloads and
# the shape checks. round7_inputs verifies the cached public7 archives against
# the lock and never re-pins.
CHECKS=(('spmm.public_data',),('spmm.holdout',),('spmm.holdout3',),('spmm.large_inputs',),
        ('spmm.round6_public',),('spmm.round7_inputs','--verify'))


def source_state():
    # The input locks, the task book and the pre-registered grid belong to the
    # measured source state, together with every spmm/*.py|cpp|cu and test.
    return previous((Path('execute_round7.py'),Path('scripts/export_round7.py'),Path('scripts/round7_tune.py'),
                     Path('docs/round7/public7.json'),Path('docs/round7/synthetic.csv'),
                     Path('docs/round7/protocol.md'),Path('docs/round7/solver.md'),
                     Path('docs/round7/calibration.md'),Path('docs/round7/large.md'),
                     Path('docs/round7/fixes.md'),Path('ROUND7_4060.md'),Path('AGENTS.md')))


def measured(backend,folder,smoke=False):
    """The smoke run stops at the first error. In the formal run a failing
    report is recorded next to the run and rebuilt from the raw data with a
    separately committed fix; the measurements are kept (task book, stage C)."""
    if smoke:
        return run(backend,folder,smoke=True)
    run(backend,folder,report=False)
    try:
        round7_report.summarize(folder)
    except Exception:
        text=traceback.format_exc()
        print(text,flush=True)
        (folder.parent/'report_error.log').write_text(text,encoding='utf8')


def validate(folder,smoke=False):
    result=round7_verify.validate(folder,smoke)
    if smoke:
        # Corrupted copies of the fresh smoke archive must all be rejected;
        # what it cannot contain is repeated on the formal archive.
        acc=round7_verify.acceptance(folder)
        invariant(not acc['accepted'],'corrupted smoke archive accepted: '+', '.join(acc['accepted']))
        dump(Path(folder)/'acceptance.json',dict(smoke=acc,formal=None))
    return result


def completed(source_sha256):
    """Run numbers of this source state that already finished (verified or
    review), so that a second start does not repeat a complete campaign."""
    done=[]
    for path in sorted(Path('results').glob('RTX4060_R7_*/status.json')):
        try:
            state=json.loads(path.read_text(encoding='utf8'))
        except (OSError,ValueError):
            continue
        if state.get('status') in ('verified','review') and state.get('source_sha256')==source_sha256:
            done.append(path.parent.name)
    return done


def campaign(run,validate,source_state,checks,smoke_only=False,force=False):
    os.chdir(ROOT)
    state=source_state()
    if not smoke_only and not force:
        done=completed(state['source_sha256'])
        if done:
            print('Complete runs of this source state already exist: '+', '.join(done)+
                  ' (use --force to run it again)',flush=True)
            return 3
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name=f'RTX4060_R7_{stamp}-{os.getpid()}'
    base=Path('results')/name
    base.mkdir(parents=True)
    print('Run directory:',base,flush=True)
    info=dict(run_id=name,status='incomplete',protocol='round7',python=platform.python_version(),
              system='WSL2' if 'microsoft' in platform.release().lower() else platform.system(),
              clocksource=read_clocksource(),**state)
    try:
        info.update(device_info())
        print(json.dumps(info,indent=2),flush=True)
        env=dict(os.environ,SPMM_REQUIRE_CUDA='1')
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],
                       env=env,check=True)
        from spmm.cpu_backend import native
        from spmm.cuda_backend import CUDA
        native()
        backend=CUDA()
        run(backend,base/'smoke',smoke=True)
        validate(base/'smoke',smoke=True)
        if smoke_only:
            info['status']='smoke_only'
        else:
            # Ensure downloads and shape checks finish before timing the calibration.
            for module,*args in checks:
                subprocess.run([sys.executable,'-m',module,*args],check=True)
            info['clocksource']=read_clocksource()
            if info['system']=='WSL2' and info['clocksource']!='acpi_pm':
                # The WSL tsc clock runs 4-5 percent off (development record,
                # section 2); a formal run under it would only be a review case.
                raise RuntimeError('set the acpi_pm clocksource before the formal run')
            run(backend,base/'full')
            outcome=validate(base/'full')
            if outcome['gpu']!=info['gpu']:
                raise RuntimeError('Device changed during run')
            acc=round7_verify.acceptance(base/'full',smoke=False,only=round7_verify.FORMAL_ONLY)
            invariant(not acc['accepted'],'corrupted formal archive accepted: '+', '.join(acc['accepted']))
            smoke_acc=json.loads((base/'smoke'/'acceptance.json').read_text(encoding='utf8'))['smoke']
            dump(base/'full'/'acceptance.json',dict(smoke=smoke_acc,formal=acc))
            info.update(outcome)
            info.update({k+'_end':v for k,v in source_state().items()})
            info['status']='review' if round7_verify.review(info) else 'verified'
            dump(base/'full'/'provenance.json',info)
    except (Exception,KeyboardInterrupt):
        traceback.print_exc()
        (base/'error.log').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        dump(base/'status.json',info)
        print('Status:',info['status'],'Directory:',base,flush=True)
    return dict(verified=0,review=2,incomplete=1,smoke_only=1)[info['status']]


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke-only',action='store_true')
    cli.add_argument('--force',action='store_true',help='run although this source state already has a complete run')
    args=cli.parse_args()
    # The public7 lock check is offline (--verify re-hashes the cached
    # archives against the lock); the campaign then runs its module list,
    # which finishes the downloads and shape checks before any calibration
    # timing.
    subprocess.run([sys.executable,'-m','spmm.round7_inputs','--verify'],check=True)
    sys.exit(campaign(measured,validate,source_state,CHECKS,args.smoke_only,args.force))
