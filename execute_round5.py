"""Run the full R5 protocol on the 4060 only. Never modify Git or upload results."""
from pathlib import Path
import sys
from execute_round2 import campaign, source_state as previous
from spmm import round5_verify
from spmm.round5 import run


def source_state():
    # The input lock, the task book and the pre-registered grid belong to the
    # measured source state, together with every spmm/*.py|cpp|cu and test.
    return previous((Path('execute_round5.py'),Path('scripts/export_round5.py'),
                     Path('docs/round5/inputs.csv'),Path('docs/round5/protocol.md'),
                     Path('ROUND5_4060.md'),Path('scripts/round5_pilot.py')))


def validate(folder,smoke=False):
    result=round5_verify.validate(folder,smoke)
    if smoke:
        # Corrupted copies of the fresh smoke archive must all be rejected.
        round5_verify.acceptance(folder)
    return result


if __name__=='__main__':
    sys.exit(campaign(5,run,validate,source_state,
                      ('spmm.public_data','spmm.holdout','spmm.holdout3','spmm.large_inputs')))
