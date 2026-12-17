"""Run the full R6 protocol on the 4060 only. Never modify Git or upload results."""
from pathlib import Path
import subprocess
import sys
import traceback
from execute_round2 import campaign, source_state as previous
from spmm import round6_report, round6_verify
from spmm.round6 import run


def source_state():
    # The input locks, the task book and the pre-registered grid belong to the
    # measured source state, together with every spmm/*.py|cpp|cu and test.
    return previous((Path('execute_round6.py'),Path('scripts/export_round6.py'),
                     Path('scripts/round6_tail_sweep.py'),Path('docs/round6/inputs.csv'),
                     Path('docs/round6/public.csv'),Path('docs/round6/protocol.md'),
                     Path('ROUND6_4060.md'),Path('scripts/round6_pilot.py')))


def measured(backend,folder,smoke=False):
    """The smoke run stops at the first error. In the formal run a failing
    report is recorded next to the run and rebuilt from the raw data with a
    separately committed fix; the measurements are kept (task book, stage D)."""
    if smoke:
        return run(backend,folder,smoke=True)
    run(backend,folder,report=False)
    try:
        round6_report.summarize(folder)
    except Exception:
        text=traceback.format_exc()
        print(text,flush=True)
        (folder.parent/'report_error.log').write_text(text,encoding='utf8')


def validate(folder,smoke=False):
    result=round6_verify.validate(folder,smoke)
    if smoke:
        # Corrupted copies of the fresh smoke archive must all be rejected.
        round6_verify.acceptance(folder)
    return result


if __name__=='__main__':
    # The input lock check needs its flag; the campaign runs its module list,
    # which finishes the downloads and shape checks before any calibration
    # timing, without arguments.
    subprocess.run([sys.executable,'-m','spmm.round6_inputs','--check'],check=True)
    sys.exit(campaign(6,measured,validate,source_state,
                      ('spmm.public_data','spmm.holdout','spmm.holdout3','spmm.large_inputs',
                       'spmm.round6_public')))
