"""Verify and export a public R4 bundle, excluding local logs and data files."""
import argparse
from pathlib import Path
import sys
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_round2 import export_checked,DEST
from spmm.round4_verify import validate
from spmm.round4 import LS

FILES=tuple(phase+'_'+suffix for phase in ('cal','train','tune','test')
            for suffix in ('events.csv','matrices.csv','memory.csv','median.csv','raw.csv','run.json','skipped.json'))+(
    'provenance.json','routes.json','solve_run.json','solve_raw.csv','solve_median.csv',
    'solve_diagnostics.csv','summary.md','selection.csv','round4_operators.csv','round4_device.csv',
    'round4_solvers.csv')+tuple('projection_'+mode+'.csv' for mode in LS)


def export(base,dest=DEST):
    return export_checked(base,dest,4,FILES,validate)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('run',type=Path)
    print(export(cli.parse_args().run))
