# SPDX-License-Identifier: LGPL-3.0-only
"""Regression tests for the optional CUDA-resident extxyz data path."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from torch.utils.data import DataLoader

from ai2pot.core import Nblist
from ai2pot.data import ExtxyzDataset, ExtxyzUsettDataset, ExtxyzUsettDataModule
from ai2pot.utils.prepot import MlffDatasetShifter


def make_frames():
    frames = []
    for index, size in enumerate([3, 2, 4, 3, 2]):
        atoms = Atoms(numbers=[8, 3, 3, 8][:size], cell=[8., 9., 10.], pbc=True,
                      positions=[[.1, 0, 0], [7.8, 0, 0], [0, 1, 0], [0, 0, 2]][:size])
        atoms.info["virial"] = np.eye(3) * (index + 1)
        atoms.calc = SinglePointCalculator(atoms, energy=float(index),
                                           forces=np.full((size, 3), index / 10.))
        frames.append(atoms)
    return frames


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestExtxyzUsett(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / 'sample.xyz')
        self.predict = str(Path(tmp.name) / 'unlabelled.xyz')
        frames = make_frames()
        write(self.path, frames)
        write(self.predict, [a.copy() for a in frames])

    def test_equivalence(self):
        for dtype in (torch.float32, torch.float64):
            for virial in (True, False):
                with self.subTest(dtype=dtype, virial=virial):
                    args = dict(rcut=3., umax_num_neigh_atoms=13, pbc_xyz=[True, False, False],
                                sort=virial, type_map=[8, 3], torch_float_dtype=dtype,
                                has_virial=virial)
                    old = ExtxyzDataset(self.path, **args)
                    with patch.object(Nblist, 'find_info4mlff', wraps=Nblist.find_info4mlff) as find:
                        new = ExtxyzUsettDataset(self.path, **args)
                        self.assertEqual(find.call_count, len(old))
                        self.assertEqual(len(new[0]), 10 if virial else 9)
                        self.assertEqual(new.type_map, [8, 3])
                        self.assertEqual(new[-1][4].shape, (4, 13, 3))
                        self.assertEqual(new.cache_bytes, sum(x.nbytes for x in new[0])*len(new))
                        for _ in range(2):
                            batches = list(DataLoader(new, batch_size=2))
                        self.assertEqual(find.call_count, len(old))
                    self.assertEqual([len(b[0]) for b in batches], [2, 2, 1])
                    for ref, got in zip(DataLoader(old, batch_size=2), batches):
                        self.assertTrue(all(t.is_cuda and t.is_contiguous() for t in got))
                        torch.testing.assert_close([t.cpu() for t in got], ref, atol=0, rtol=0)
                    np.testing.assert_array_equal(MlffDatasetShifter(old).types_energy_shifts,
                                                  MlffDatasetShifter(new).types_energy_shifts)

    def test_splits(self):
        dm = ExtxyzUsettDataModule(self.path, self.path, self.path, self.predict,
                                   batch_size=2, rcut=3., umax_num_neigh_atoms=12,
                                   type_map=[8, 3], has_virial=True, device="cuda:0")
        with patch.object(Nblist, 'find_info4mlff', wraps=Nblist.find_info4mlff) as find:
            self.assertEqual(find.call_count, 0)
            dm.setup("fit")
            self.assertIs(dm.trainset_dataset, dm.validset_dataset)
            self.assertEqual(find.call_count, 5)
            dm.setup("validate")
            dm.setup("test")
            dm.setup("fit")
            self.assertIs(dm.testset_dataset, dm.trainset_dataset)
            for loader in [dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()]:
                self.assertEqual(loader.num_workers, 0)
                self.assertEqual(len(loader), 3)
                energies = torch.cat([b[7] for b in loader])
                self.assertEqual(sorted(energies.tolist()), list(range(5)))
            self.assertEqual(energies.tolist(), list(range(5)))
            self.assertEqual(find.call_count, 5)
            dm.setup("predict")
            dm.setup()
            batches = list(dm.predict_dataloader())
            self.assertTrue(all(len(b) == 7 and b[4].is_cuda for b in batches))
            self.assertEqual(find.call_count, 10)

    def test_train_only(self):
        dm = ExtxyzUsettDataModule(trainset_path=self.path, rcut=3.)
        dm.setup("fit")
        self.assertEqual(dm.val_dataloader(), [])
        self.assertEqual(len(dm.train_dataloader()), 5)

    def test_insufficient_capacity(self):
        for dtype in (torch.float32, torch.float64):
            with self.assertRaisesRegex(ValueError, "umax_num_neigh_atoms=1 is too small"):
                ExtxyzUsettDataset(self.path, 3., 1, torch_float_dtype=dtype)


if __name__ == "__main__":
    unittest.main()
