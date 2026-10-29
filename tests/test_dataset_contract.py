"""Pairing and scene-leakage regressions, not a synthetic research dataset."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT
from verify_dataset import audit


class DatasetContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / 'runs')
        self.root = Path(self.tmp.name)
        for split in ('train', 'test'):
            for kind in ('input', 'target'):
                (self.root / split / kind).mkdir(parents=True)
        for i in range(12):
            self.pair('train', str(i), i + 1)
        self.pair('test', '0', 200)

    def tearDown(self):
        self.tmp.cleanup()

    def pair(self, split, sample, value):
        for kind in ('input', 'target'):
            Image.fromarray(np.full((12, 12, 3), value + (kind == 'input'), dtype=np.uint8)).save(self.root / split / kind / (sample + '.png'))

    def test_deterministic_disjoint_and_test_sealed(self):
        a, _ = audit(self.root, 'test-fixture')
        b, _ = audit(self.root, 'test-fixture')
        self.assertEqual(a, b)
        self.assertTrue(all(r['project_split'] == 'sealed_test' for r in a if r['original_split'] == 'test'))
        self.assertTrue({r['scene_id'] for r in a if r['project_split'] == 'train'}.isdisjoint({r['scene_id'] for r in a if r['project_split'] == 'dev'}))

    def test_orphan_rejected(self):
        (self.root / 'train/target/1.png').unlink()
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            audit(self.root, 'test-fixture')

    def test_shape_mismatch_rejected(self):
        Image.fromarray(np.zeros((13, 12, 3), np.uint8)).save(self.root / 'train/target/1.png')
        with self.assertRaisesRegex(ValueError, 'Shape mismatch'):
            audit(self.root, 'test-fixture')

    def test_train_test_pixel_overlap_rejected(self):
        self.pair('test', '0', 1)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            audit(self.root, 'test-fixture')

    def test_clean_duplicates_share_split(self):
        self.pair('train', 'other_rain', 1)
        rows, _ = audit(self.root, 'test-fixture')
        first = next(r for r in rows if r['sample_id'] == 'train/0')
        duplicate = next(r for r in rows if r['sample_id'] == 'train/other_rain')
        self.assertEqual(first['project_split'], duplicate['project_split'])

    def test_scene_map_cannot_split_identical_clean(self):
        self.pair('train', 'other_rain', 1)
        with self.assertRaisesRegex(ValueError, 'identical clean'):
            audit(self.root, 'test-fixture', scene_map={'train/0': 'scene-A', 'train/other_rain': 'scene-B'})

    def test_fixture_only_has_no_development_or_test_claim(self):
        rows, summary = audit(self.root, 'test-fixture', fixture_only=True)
        self.assertEqual(set(r['project_split'] for r in rows), {'engineering_fixture'})
        self.assertTrue(summary['fixture_only'])


if __name__ == '__main__':
    unittest.main()
