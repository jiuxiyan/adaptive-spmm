"""Verify and export a public R6 bundle, excluding local logs and data files."""
import argparse
from pathlib import Path
import sys
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_round2 import export_checked,DEST
from spmm import round6_design as design
from spmm.round6_verify import validate

PHASES=tuple(f'{phase}_{block}' for phase in (*design.CAL,*design.TEST) for block in ('base','wide'))
FILES=tuple(phase+'_'+suffix for phase in PHASES
            for suffix in ('events.csv','matrices.csv','memory.csv','median.csv','raw.csv','run.json',
                           'skipped.json'))+(
    'provenance.json','routes.json','design.json','online_check.csv','online_check.json',
    'calibration_nested.csv','solve_run.json','solve_raw.csv','solve_median.csv','solve_diagnostics.csv',
    'summary.md','analysis.md','selection.csv','round6_operators.csv','round6_device.csv',
    'round6_solvers.csv','round6_endpoints.csv','candidate_space.csv','new_paths.csv','decision_costs.csv',
    'feature_masking.csv','solve_triggers.csv','solve_timing.csv','minimum_check.csv','factorial.csv',
    'controlled_pairs.csv','amortization.csv',
    'application_ablation_run.json','application_ablation_raw.csv',
    'application_ablation.csv','application_ablation_mirror.csv',
    'rank_stress.csv','gpu_state.json')+tuple('projection_'+mode+'.csv' for mode in design.LS)


def export(base,dest=DEST):
    return export_checked(base,dest,6,FILES,validate)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('run',type=Path)
    print(export(cli.parse_args().run))
