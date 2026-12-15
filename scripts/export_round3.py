"""Validate, screen and export a single R3 measurement directory. Never push."""
import argparse
from pathlib import Path
import sys
if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_round2 import export_checked, DEST, FILES as R2
from spmm.round3_verify import validate

FILES = tuple(x for x in R2 if not x.startswith('round2_')) + tuple(
    'train_'+x[4:] for x in R2 if x.startswith('cal_')) + (
    'projection_hybrid.csv','resident.csv','resident_skipped.json',
    'round3_operators.csv','round3_solvers.csv','round3_device.csv','selection.csv')


def export(base,dest=DEST):
    return export_checked(base,dest,3,FILES,validate)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    print(export(p.parse_args().run))
