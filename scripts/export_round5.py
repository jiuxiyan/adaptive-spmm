"""Verify and export a public R5 bundle, excluding local logs and data files."""
import argparse
from pathlib import Path
import sys
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_round2 import export_checked,DEST
from spmm.round5_design import CAL,TEST
from spmm.round5_verify import validate

PHASES=tuple(f'{phase}_{block}' for phase in (*CAL,*TEST) for block in ('base','wide'))
FILES=tuple(phase+'_'+suffix for phase in PHASES
            for suffix in ('events.csv','matrices.csv','memory.csv','median.csv','raw.csv','run.json',
                           'skipped.json'))+(
    'provenance.json','routes.json','design.json','solve_run.json','solve_raw.csv','solve_median.csv',
    'solve_diagnostics.csv','summary.md','selection.csv','round5_operators.csv','round5_device.csv',
    'round5_solvers.csv','round5_formats.csv','candidate_space.csv','transfer_run.json',
    'transfer_diagnostics.csv','transfer_matrices.csv','transfer_skipped.json','transfer_summary.csv',
    'rank_stress.csv','solve_timing.csv','gpu_state.json')+tuple('projection_'+mode+'.csv' for mode in ('svd','hybrid','guarded'))


def export(base,dest=DEST):
    return export_checked(base,dest,5,FILES,validate)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('run',type=Path)
    print(export(cli.parse_args().run))
