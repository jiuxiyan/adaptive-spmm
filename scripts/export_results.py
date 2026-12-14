"""Export one completed NVIDIA run locally. Never stages files or contacts GitHub."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
from execute_4060 import EXPECTED, audit_full
from verify import check_phase, check_solver

DEST = ROOT / 'benchmarks' / 'rtx4060'
FILES = tuple(f'{phase}_{name}' for phase in ('cal', 'test') for name in (
    'run.json', 'matrices.csv', 'raw.csv', 'median.csv', 'events.csv', 'skipped.json'
)) + ('test_comparison.csv', 'test_summary.csv', 'solve_run.json', 'solve_raw.csv',
      'solve_median.csv', 'solve_trace.json', 'solve_comparison.csv',
      'projection_check.csv', 'provenance.json', 'summary.md')
PRIVATE = re.compile(
    r'(?i)(?:/(?:users|home|root)/|[A-Z]:[\\/]+users[\\/]+|~/|'
    r'github_pat_|gh[pousr]_[a-z0-9]{12,}|sk-[a-z0-9_-]{16,}|AKIA[A-Z0-9]{16}|'
    r'-----BEGIN [^-]*PRIVATE KEY|bearer\s+\S+|[\w.+-]+@[\w.-]+\.\w+|'
    r'(?:token|secret|password|api[_-]?key)["\x27]?\s*[:=])'
)


def checked(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected regular file: {path.name}')
    return path.read_bytes()


def validate(folder, state):
    provenance = json.loads((folder / 'provenance.json').read_bytes())
    if provenance != {k: v for k, v in state.items() if k not in ('last_command', 'error')}:
        raise ValueError('Local status and public provenance disagree')
    head = provenance['git_head']
    if not (head is None and state['status'] == 'review'):
        if not re.fullmatch(r'(?:[a-f0-9]{40}|[a-f0-9]{64})', head or ''):
            raise ValueError('Invalid experiment git_head')
    if not re.fullmatch(r'[a-f0-9]{64}', provenance['source_sha256']):
        raise ValueError('Invalid experiment source hash')
    gpu = state['gpu']
    if not re.fullmatch(r'(?:NVIDIA )?(?:GeForce )?RTX\s*4060(?: Laptop GPU)?', gpu, re.I):
        raise ValueError('Expected an NVIDIA RTX 4060')
    audited = dict(gpu=gpu)
    audit_full(folder, audited)
    if any(state[k] != v for k, v in audited.items()):
        raise ValueError('Row counts, event coverage or convergence disagree with provenance')
    if state['status'] == 'verified' and (audited['counts'] != EXPECTED or
            any(audited['skips'].values()) or audited['unconverged'] or
            not audited['events_complete'] or not audited['projections_complete']):
        raise ValueError('Unexpected verified status for an incomplete measurement')
    for phase in ('cal', 'test', 'solve'):
        meta = json.loads((folder / f'{phase}_run.json').read_bytes())
        device = meta['device']
        if (not all(device.get(k) for k in ('driver', 'cuda_runtime', 'cusparse')) or
                'cusparse' not in meta['methods'] or
                {'reg', 'scipy', 'apple', 'scipy_bsr'}.intersection(meta['methods'])):
            raise ValueError(f'Inconsistent CUDA metadata: {phase}')
    for phase in ('cal', 'test'):
        with (folder / f'{phase}_events.csv').open(encoding='utf8', newline='') as f:
            if not any(r['method'] == 'cusparse' and float(r['device_ms']) > 0
                       for r in csv.DictReader(f)):
                raise ValueError(f'Missing cuSPARSE event times: {phase}')
    report = folder / 'summary.md'
    if gpu not in report.read_text(encoding='utf8'):
        raise ValueError('Report is for another device')
    if check_phase(folder, 'cal') & check_phase(folder, 'test'):
        raise ValueError('Calibration and test matrices overlap')
    check_solver(folder)
    if state['status'] == 'review':
        report.write_text('> **待复核 · review**　本次记录需要复核，原因见 provenance.json。\n\n'
                          + report.read_text(encoding='utf8'), encoding='utf8')


def export(run, dest=DEST):
    run = Path(run)
    state = json.loads(checked(run / 'status.json'))
    run_id = state['run_id']
    if not re.fullmatch(r'RTX4060_[0-9]{8}T[0-9]{6}Z-[0-9]+', run_id) or run_id != run.name:
        raise ValueError('Run ID does not match directory')
    if state['status'] not in ('verified', 'review'):
        raise ValueError('Incomplete runs cannot be exported')
    target = dest / run_id
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Output already exists: {target}')
    source = run / 'full'
    if run.is_symlink() or source.is_symlink():
        raise ValueError('Expected a real run directory')
    # Verify the exact bytes to be exported. Never copy the local status or logs.
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        for name in FILES:
            data = checked(source / name)
            text = data.decode('utf8')
            if name.endswith('.json'):
                text = json.dumps(json.loads(text), ensure_ascii=False)
            if PRIVATE.search(text):
                raise ValueError(f'Possible personal path or credential in {name}')
            (stage / name).write_bytes(data)
        validate(stage, state)
        target.mkdir(parents=True, exist_ok=False)
        try:
            for name in FILES:
                shutil.copyfile(stage / name, target / name)
        except BaseException:
            shutil.rmtree(target)
            raise
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='results/RTX4060_<UTC>-<pid>')
    args = parser.parse_args()
    try:
        print(export(args.run))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f'Export refused: {exc}\n')
