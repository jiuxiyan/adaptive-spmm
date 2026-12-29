"""Verify and export a public R7 bundle, excluding local logs and data files.

The whitelist is R7's own (task book, stage C): every rectangle including the
separate k=128 stress block and the 27-round diagnostic, the freeze and route
files, the extended selection record, the clock record, the complete solve
with its mirrors, failures and projection checks, and the report tables.
Status follows round7_verify.review (clock deviations and stress skips
included). No file may exceed the GitHub limit; a larger file would have to
be split by rectangle with the order checked by the reader and the manifest.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.export_results import checked, PRIVATE, DEST
from spmm import round7 as p, round7_design as design
from spmm.round7_verify import validate, review

LIMIT=90*2**20   # GitHub refuses files above 100 MB
BLOCK_FILES=('events.csv','matrices.csv','memory.csv','median.csv','raw.csv','run.json','skipped.json')
COMMON=('provenance.json','acceptance.json','metadata7.json','routes.json','design.json','online_check.csv','online_check.json',
        'selection.csv','clock.json','gpu_state.json','public7_precheck.json','public7_memory_peak.json',
        'calibration_nested.csv','calibration_nested_parameters.csv','v6_control_nested.csv','offline_control_nested.csv')
SOLVE=('solve_run.json','solve_raw.csv','solve_diagnostics.csv','solve_ablation.csv','solve_mirror.csv','solve_memory.csv',
       'solve_failures.csv','rank_stress.csv')
REPORT=('summary.md','analysis.md','round7_operators.csv','round7_device.csv','round7_solvers.csv','solver_ablation.csv',
        'round7_endpoints.csv','headroom.csv','candidate_space.csv','new_paths.csv','decision_costs.csv',
        'feature_masking.csv','replay_attribution.csv','replay_cells.csv','solve_triggers.csv','solve_timing.csv',
        'minimum_check.csv','amortization.csv','clock_check.csv','kernel_resources.csv','jitter.csv','failures.csv',
        'public7_cells.csv','stress_cells.csv')


def files(src):
    """The whitelist of one completed formal run, in a fixed order."""
    out=[f'{phase}_{block}_{suffix}' for phase in (*design.CAL,*design.TEST) for block in ('base','wide')
         for suffix in BLOCK_FILES]
    out+=['public7_stress_'+suffix for suffix in BLOCK_FILES]
    out+=list(COMMON)
    note=json.loads((src/'diagnostic27.json').read_text(encoding='utf8')) if (src/'diagnostic27.json').exists() else None
    if note:
        out.append('diagnostic27.json')
        for block in note['blocks']:
            out+=['%s_%s'%(block['block'],suffix) for suffix in BLOCK_FILES]
    out+=list(SOLVE)+[f'projection_{mode}.csv' for mode in p.LS]+list(REPORT)
    return out


def export(base,dest=DEST):
    src=base/'full'
    state=json.loads(checked(base/'status.json'))
    if (not re.fullmatch(r'RTX4060_R7_'+r'[0-9]{8}T[0-9]{6}Z-[0-9]+',base.name)
            or state['run_id']!=base.name or state['protocol']!='round7'
            or state['status'] not in ('verified','review') or base.is_symlink() or src.is_symlink()):
        raise ValueError('Not a completed round 7 run')
    target=dest/base.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp)/'checked'
        work.mkdir()
        for name in files(src):
            data=checked(src/name)
            if len(data)>LIMIT:
                raise ValueError(f'{name} exceeds the GitHub limit; split it by rectangle first')
            text=data.decode('utf8')
            if name.endswith('.json'):
                text=json.dumps(json.loads(text),ensure_ascii=False)
            if PRIVATE.search(text):
                raise ValueError(f'Private path or potential credential in {name}')
            (work/name).write_bytes(data)
        info=json.loads((work/'provenance.json').read_text(encoding='utf8'))
        if info!=state or any(info[k]!=v for k,v in validate(work).items()):
            raise ValueError('Evidence does not match run metadata')
        if state['status']!=('review' if review(info) else 'verified'):
            raise ValueError('Review status missing')
        if state['status']=='review':
            summary=work/'summary.md'
            summary.write_text('> **待复核 · review** 本轮有待检查项目，详见 provenance.json 与 failures.csv。\n\n'
                               +summary.read_text(encoding='utf8'),encoding='utf8')
        work.rename(target)
    return target


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path)
    print(export(cli.parse_args().run))
