# Copyright (C) 2025 Hanyu Liu
#
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of AI2Pot.
#
# AI2Pot is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as
# published by the Free Software Foundation, version 3 of the License.
#
# AI2Pot is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with AI2Pot. If not, see <https://www.gnu.org/licenses/>.


from pathlib import Path
from typing import List, Union, Optional
import torch
from torch.utils.data import DataLoader
from lightning import LightningDataModule
from ase import Atoms

from ai2pot.data.mlffdataset import ExtxyzDataset, ExtxyzUsettDataset


class ExtxyzDataModule(LightningDataModule):
    def __init__(self,
                 trainset_path: Union[str, None] = None,
                 validset_path: Union[str, None] = None,
                 testset_path: Union[str, None] = None,
                 predict_path: Union[str, None] = None,
                 batch_size: int = 1,
                 rcut: float = 6.0,
                 umax_num_neigh_atoms: int = 200,
                 pbc_xyz: List[bool] = [True, True, True],
                 sort: bool = True,
                 torch_float_dtype: torch._C.dtype = torch.float32,
                 has_virial: bool = False,
                 type_map: Optional[List[int]] = None):
        super(ExtxyzDataModule, self).__init__()
        
        self.trainset_path: str = trainset_path
        self.validset_path: str = validset_path
        self.testset_path: str = testset_path
        self.predict_path: str = predict_path
        self.batch_size: int = batch_size
        self.rcut: float = rcut
        self.umax_num_neigh_atoms: int = umax_num_neigh_atoms
        self.pbc_xyz: List[bool] = pbc_xyz
        self.sort: bool = sort
        self.torch_float_dtype: torch._C.dtype = torch_float_dtype
        self.has_virial: bool = has_virial
        self.type_map: Optional[List[int]] = type_map

        self.save_hyperparameters(ignore=['torch_float_dtype',
                                          'type_map'])


    def setup(self, stage: Optional[str] = None):
        if (stage == "fit") or (stage is None):
            self.trainset_dataset = ExtxyzDataset(filename=self.trainset_path,
                                                  rcut=self.rcut,
                                                  umax_num_neigh_atoms=self.umax_num_neigh_atoms,
                                                  pbc_xyz=self.pbc_xyz,
                                                  sort=self.sort,
                                                  torch_float_dtype=self.torch_float_dtype,
                                                  has_virial=self.has_virial,
                                                  type_map=self.type_map)
            self.validset_dataset = ExtxyzDataset(filename=self.validset_path,
                                                  rcut=self.rcut,
                                                  umax_num_neigh_atoms=self.umax_num_neigh_atoms,
                                                  pbc_xyz=self.pbc_xyz,
                                                  sort=self.sort,
                                                  torch_float_dtype=self.torch_float_dtype,
                                                  has_virial=self.has_virial,
                                                  type_map=self.type_map)
        if (stage == "test") or (stage is None):
            self.testset_dataset = ExtxyzDataset(filename=self.testset_path,
                                                 rcut=self.rcut,
                                                 umax_num_neigh_atoms=self.umax_num_neigh_atoms,
                                                 pbc_xyz=self.pbc_xyz,
                                                 sort=self.sort,
                                                 torch_float_dtype=self.torch_float_dtype,
                                                 has_virial=self.has_virial,
                                                 type_map=self.type_map)
        if (stage == "predict") or (stage is None):
            self.predictset_dataset = ExtxyzDataset(filename=self.predict_path,
                                                    rcut=self.rcut,
                                                    umax_num_neigh_atoms=self.umax_num_neigh_atoms,
                                                    pbc_xyz=self.pbc_xyz,
                                                    sort=self.sort,
                                                    torch_float_dtype=self.torch_float_dtype,
                                                    has_virial=self.has_virial,
                                                    type_map=self.type_map)


    def train_dataloader(self):
        # trainer.fit(model, datamodule=dm)
        return DataLoader(dataset=self.trainset_dataset,
                          batch_size=self.batch_size,
                          shuffle=True)
    

    def val_dataloader(self):
        # trainer.fit(model, datamodule=dm)
        return DataLoader(dataset=self.validset_dataset,
                          batch_size=self.batch_size,
                          shuffle=True)
    

    def test_dataloader(self):
        # trainer.test(model, datamodule=dm)
        return DataLoader(dataset=self.testset_dataset,
                          batch_size=self.batch_size,
                          shuffle=False)

    
    def predict_dataloader(self):
        # trainer.predict(model, datamodule=dm)
        return DataLoader(dataset=self.predictset_dataset,
                          batch_size=self.batch_size,
                          shuffle=False)


class ExtxyzUsettDataModule(ExtxyzDataModule):
    """Opt-in CUDA data cache for static extxyz files.

    setup() runs in each Lightning process on its assigned GPU. Identical
    split paths share a single dataset, including across repeated setup calls.
    Recreate the module if the input files or preprocessing settings change.
    """

    def __init__(self,
                 trainset_path: Optional[str] = None,
                 validset_path: Optional[str] = None,
                 testset_path: Optional[str] = None,
                 predict_path: Optional[str] = None,
                 batch_size: int = 1,
                 rcut: float = 6.0,
                 umax_num_neigh_atoms: int = 200,
                 pbc_xyz: Optional[List[bool]] = None,
                 sort: bool = True,
                 torch_float_dtype: torch.dtype = torch.float32,
                 has_virial: bool = False,
                 type_map: Optional[List[int]] = None,
                 *,
                 device: Optional[Union[str, torch.device]] = None):
        super().__init__(trainset_path, validset_path, testset_path, predict_path,
                         batch_size, rcut, umax_num_neigh_atoms,
                         list(pbc_xyz) if pbc_xyz is not None else [True] * 3,
                         sort, torch_float_dtype, has_virial, type_map)
        self._device = torch.device(device) if device is not None else None
        self._datasets = {}

    def setup(self, stage: Optional[str] = None):
        device = self._device
        if device is None:
            device = self.trainer.strategy.root_device if self.trainer else torch.device("cuda")
        if device.type == "cuda" and device.index is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())

        def dataset(path):
            key = (Path(path).resolve(), device)
            if key not in self._datasets:
                self._datasets[key] = ExtxyzUsettDataset(
                    filename=path, rcut=self.rcut, umax_num_neigh_atoms=self.umax_num_neigh_atoms,
                    pbc_xyz=self.pbc_xyz, sort=self.sort, torch_float_dtype=self.torch_float_dtype,
                    has_virial=self.has_virial, type_map=self.type_map, device=device)
            return self._datasets[key]

        if stage in (None, "fit") and self.trainset_path is not None:
            self.trainset_dataset = dataset(self.trainset_path)
        if stage in (None, "fit", "validate") and self.validset_path is not None:
            self.validset_dataset = dataset(self.validset_path)
        if stage in (None, "test") and self.testset_path is not None:
            self.testset_dataset = dataset(self.testset_path)
        if stage in (None, "predict") and self.predict_path is not None:
            self.predictset_dataset = dataset(self.predict_path)

    def val_dataloader(self):
        if self.validset_path is None:
            return []
        return super().val_dataloader()
