"""File export boundary checks using a temporary directory, without performance data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from scripts import export_round2 as exporter


class RoundTwoExport(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.base=self.root/'RTX4060_R2_20000101T000000Z-1'
        self.dest=self.root/'public'
        self.full=self.base/'full'
        self.full.mkdir(parents=True)
        self.state=dict(protocol='round2',run_id=self.base.name,status='review',
                        source_sha256='test',source_sha256_end='test',input_changes=['fixture'],
                        skips=0,unconverged=0)
        self.save()
        for name in exporter.FILES:
            if name!='provenance.json':
                (self.full/name).write_text('{}' if name.endswith('.json') else 'temporary fixture')
        (self.full/'local.log').write_text('not for export')

    def save(self):
        for file in (self.base/'status.json',self.full/'provenance.json'):
            file.write_text(json.dumps(self.state))

    def test_local_data_excluded_and_no_clobber(self):
        with patch.object(exporter,'validate',return_value={'skips':0}) as verify:
            target=exporter.export(self.base,self.dest)
            self.assertEqual(verify.call_count,1)
            self.assertEqual({p.name for p in target.iterdir()},set(exporter.FILES))
            self.assertIn('review',(target/'summary.md').read_text())
            self.assertNotIn('review',(self.full/'summary.md').read_text())
            with self.assertRaises(FileExistsError):
                exporter.export(self.base,self.dest)

    def test_failures(self):
        self.state.update(status='incomplete')
        self.save()
        with self.assertRaises(ValueError):
            exporter.export(self.base,self.dest)
        self.state.update(status='verified')
        self.save()
        with patch.object(exporter,'validate',return_value={'skips':0}):
            with self.assertRaisesRegex(ValueError,'Review'):
                exporter.export(self.base,self.dest)
        self.assertFalse((self.dest/self.base.name).exists())
        (self.full/'summary.md').write_text('/home/example/private')
        with self.assertRaisesRegex(ValueError,'Private'):
            exporter.export(self.base,self.dest)
