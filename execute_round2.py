"""RTX 4060 only. Runs a smoke test then a new, separately versioned campaign."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import datetime
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from execute_4060 import ROOT,device_info,sources,revision,source_digest
from spmm.round2 import run,dump
from spmm.round2_verify import validate,needs_review


def source_state(extra=()):
    paths=sorted(set(sources()+[Path('execute_round2.py'),Path('scripts/export_round2.py')]+list(extra)))
    return dict(**revision(paths),source_sha256=source_digest(paths))


def execute():
    return campaign(2, run, validate, source_state, ('spmm.public_data','spmm.holdout'))


def campaign(version, run, validate, source_state, modules):
    os.chdir(ROOT)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    name=f'RTX4060_R{version}_{stamp}-{os.getpid()}'
    base=Path('results')/name
    base.mkdir(parents=True)
    print('Run directory:',base,flush=True)
    info=dict(run_id=name,status='incomplete',protocol=f'round{version}',python=platform.python_version(),
              system='WSL2' if 'microsoft' in platform.release().lower() else platform.system(),
              **source_state())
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
        # Ensure downloads and shape checks finish before timing the calibration.
        for module in modules:
            subprocess.run([sys.executable,'-m',module],check=True)
        run(backend,base/'full')
        measured=validate(base/'full')
        if measured['gpu']!=info['gpu']:
            raise RuntimeError('Device changed during run')
        info.update(measured)
        info.update({k+'_end':v for k,v in source_state().items()})
        info['status']='review' if needs_review(info) else 'verified'
        dump(base/'full'/'provenance.json',info)
    except (Exception,KeyboardInterrupt):
        traceback.print_exc()
        (base/'error.log').write_text(traceback.format_exc(),encoding='utf8')
    finally:
        dump(base/'status.json',info)
        print('Status:',info['status'],'Directory:',base,flush=True)
    return dict(verified=0,review=2,incomplete=1)[info['status']]


if __name__=='__main__':
    sys.exit(execute())
