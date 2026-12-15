"""Revalidate and export public evidence only. No network, Git writes or diagnostic logs."""
import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
from scripts.export_results import checked, PRIVATE, DEST
from spmm.round2_verify import validate,needs_review

FILES=tuple(f'{phase}_{suffix}' for phase in ('cal','test') for suffix in
            ('run.json','matrices.csv','raw.csv','median.csv','events.csv','skipped.json'))+(
    'routes.json','provenance.json','solve_run.json','solve_raw.csv','solve_median.csv',
    'solve_diagnostics.csv','projection_svd.csv','projection_qr.csv',
    'summary.md','round2_operators.csv','round2_solvers.csv')


def export(base,dest=DEST):
    return export_checked(base,dest,2,FILES,validate)


def export_checked(base,dest,version,files,validate):
    src=base/'full'
    state=json.loads(checked(base/'status.json'))
    if (not re.fullmatch(f'RTX4060_R{version}_'+r'[0-9]{8}T[0-9]{6}Z-[0-9]+',base.name)
            or state['run_id']!=base.name or state['protocol']!=f'round{version}'
            or state['status'] not in ('verified','review') or base.is_symlink() or src.is_symlink()):
        raise ValueError(f'Not a completed round {version} run')
    target=dest/base.name
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work=Path(tmp)/'checked'
        work.mkdir()
        for name in files:
            data=checked(src/name)
            text=data.decode('utf8')
            if name.endswith('.json'):
                text=json.dumps(json.loads(text),ensure_ascii=False)
            if PRIVATE.search(text):
                raise ValueError(f'Private path or potential credential in {name}')
            (work/name).write_bytes(data)
        info=json.loads((work/'provenance.json').read_text())
        if info!=state or any(info[k]!=v for k,v in validate(work).items()):
            raise ValueError('Evidence does not match run metadata')
        if state['status']!=('review' if needs_review(info) else 'verified'):
            raise ValueError('Review status missing')
        if state['status']=='review':
            p=work/'summary.md'
            p.write_text('> **待复核 · review** 本轮有待检查项目，详见 provenance.json。\n\n'+p.read_text())
        work.rename(target)
    return target


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    print(export(p.parse_args().run))
