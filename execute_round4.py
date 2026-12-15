"""Run the full R4 protocol on the 4060 only. Never modify Git or upload results."""
from pathlib import Path
import sys
from execute_round2 import campaign, source_state as previous
from spmm.round4 import run
from spmm.round4_verify import validate


def source_state():
    return previous((Path('execute_round4.py'),Path('scripts/export_round4.py')))


if __name__=='__main__':
    sys.exit(campaign(4,run,validate,source_state,
                      ('spmm.public_data','spmm.holdout','spmm.holdout3','spmm.large_inputs')))
