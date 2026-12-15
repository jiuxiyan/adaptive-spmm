"""Run the complete R3 protocol. No automatic Git writes or CPU fallback."""
from pathlib import Path
import sys
from execute_round2 import campaign, source_state as previous
from spmm.round3 import run
from spmm.round3_verify import validate


def source_state():
    return previous((Path('execute_round3.py'), Path('scripts/export_round3.py')))


if __name__ == '__main__':
    sys.exit(campaign(3, run, validate, source_state,
                      ('spmm.public_data','spmm.holdout','spmm.holdout3')))
