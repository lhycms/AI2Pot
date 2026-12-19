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



import glob
from typing import List, Dict, Optional, Union

import numpy as np
from pymatgen.core import Structure
from ase import Atoms
from ase.io import read as ase_read
import torch
from torch.utils.data import Dataset

from ai2pot.core import Nblist


class ExtxyzDataset(Dataset):
    def __init__(self,
                 filename: str,
                 rcut: float,
                 umax_num_neigh_atoms: int = 200,
                 pbc_xyz: List[bool] = [True, True, True],
                 sort: bool = False,
                 torch_float_dtype: torch._C.dtype = torch.float64,
                 has_virial: bool = False,
                 type_map: Optional[List[int]] = None):
        self.atoms_list: List[Atoms] = ase_read(filename=filename, index=":")
        self.rcut: float = rcut
        self.umax_num_neigh_atoms: int = umax_num_neigh_atoms
        self.pbc_xyz: List[bool] = pbc_xyz
        self.sort: bool= sort
        self.has_virial: bool = has_virial
        if (torch_float_dtype == torch.float32):
            self.npy_float_dtype = np.float32
            self.torch_float_dtype = torch.float32
        else:
            self.npy_float_dtype = np.float64
            self.torch_float_dtype = torch.float64
        self.max_num_atoms: int = self._get_max_num_atoms()
        self.type_map: List[int] = self._get_type_map(provided_types=type_map)


    
    def __len__(self):
        return len(self.atoms_list)
    
    
    def __getitem__(self, index: int):
        cell: np.ndarray = self.atoms_list[index].get_cell().array.astype(self.npy_float_dtype)
        atom_types: List[int] = np.array( [self.type_map.index(symbol) for symbol in self.atoms_list[index].get_atomic_numbers()] ).astype(np.int32)
        coords: np.ndarray = self.atoms_list[index].get_positions().astype(self.npy_float_dtype)

        num_real_atoms: int = len(self.atoms_list[index])
        ilist: np.ndarray = np.zeros(shape=(self.max_num_atoms), dtype=np.int32)
        numneigh: np.ndarray = np.zeros(shape=(self.max_num_atoms), dtype=np.int32)
        firstneigh: np.ndarray = np.zeros(shape=(self.max_num_atoms, self.umax_num_neigh_atoms), dtype=np.int32)
        relative_coords: np.ndarray = np.zeros(shape=(self.max_num_atoms, self.umax_num_neigh_atoms, 3), dtype=self.npy_float_dtype)
        types: np.ndarray = np.zeros(shape=(self.max_num_atoms), dtype=np.int32)
        forces: np.ndarray = np.zeros(shape=(self.max_num_atoms, 3), dtype=self.npy_float_dtype)
        
        inum, ilist[:num_real_atoms], numneigh[:num_real_atoms], firstneigh[:num_real_atoms], \
        relative_coords[:num_real_atoms], types[:num_real_atoms], nghost = \
            Nblist.find_info4mlff(
                cell,
                atom_types,
                coords,
                self.rcut,
                self.umax_num_neigh_atoms,
                True,
                self.pbc_xyz,
                self.sort)
        
        try:
            forces[:num_real_atoms] = self.atoms_list[index].get_forces()
            
            if self.has_virial:
                if "virial" in self.atoms_list[index].info.keys():
                    virial = self.atoms_list[index].info["virial"].reshape(9)
                elif ("stress" in self.atoms_list[index].info.keys()):
                    virial = (-self.atoms_list[index].info["stress"] * self.atoms_list[index].get_volume()).reshape(9)
                else:
                    raise NotImplementedError("Extxyz file has no virial or stress!")
                return [
                    torch.tensor(inum, dtype=torch.int32),
                    torch.tensor(ilist, dtype=torch.int32),
                    torch.tensor(numneigh, dtype=torch.int32),
                    torch.tensor(firstneigh, dtype=torch.int32),
                    torch.tensor(relative_coords, dtype=self.torch_float_dtype),
                    torch.tensor(types, dtype=torch.int32),
                    torch.tensor(nghost, dtype=torch.int32),
                    torch.tensor(self.atoms_list[index].get_total_energy(), dtype=self.torch_float_dtype),
                    torch.tensor(forces, dtype=self.torch_float_dtype),
                    #torch.tensor(-1.0 * self.atoms_list[index].get_stress(voigt=False).reshape(9) * self.atoms_list[index].get_volume()).view(3, 3)
                    torch.tensor(virial, dtype=self.torch_float_dtype)
                ]
            else:
                return [
                    torch.tensor(inum, dtype=torch.int32),
                    torch.tensor(ilist, dtype=torch.int32),
                    torch.tensor(numneigh, dtype=torch.int32),
                    torch.tensor(firstneigh, dtype=torch.int32),
                    torch.tensor(relative_coords, dtype=self.torch_float_dtype),
                    torch.tensor(types, dtype=torch.int32),
                    torch.tensor(nghost, dtype=torch.int32),
                    torch.tensor(self.atoms_list[index].get_total_energy(), dtype=self.torch_float_dtype),
                    torch.tensor(forces, dtype=self.torch_float_dtype)
                ]
        except:
            return [
                torch.tensor(inum, dtype=torch.int32),
                torch.tensor(ilist, dtype=torch.int32),
                torch.tensor(numneigh, dtype=torch.int32),
                torch.tensor(firstneigh, dtype=torch.int32),
                torch.tensor(relative_coords, dtype=self.torch_float_dtype),
                torch.tensor(types, dtype=torch.int32),
                torch.tensor(nghost, dtype=torch.int32)
            ]

    def _get_max_num_atoms(self):
        max_num_atoms: int = 0
        for atoms in self.atoms_list:
            if (len(atoms) > max_num_atoms):
                max_num_atoms = len(atoms)
        return max_num_atoms
    
    def _get_type_map(self,
                      provided_types: Optional[List[int]]):
        #
        atom_symbol_list: List[int] = []
        for atoms in self.atoms_list:
            for tmp_symbol in np.unique(atoms.get_atomic_numbers()):
                tmp_symbol = int(tmp_symbol)
                if tmp_symbol not in atom_symbol_list:
                    atom_symbol_list.append(tmp_symbol)
        required_types: List[int] = sorted(atom_symbol_list)
    
        # 
        if provided_types is None:
            type_map: List[int] = required_types
        else:
            required_types_set = set(required_types)
            provided_types_set = set(provided_types)
            if not required_types_set.issubset(provided_types_set):
                missing_types_set = sorted(required_types_set - provided_types_set)
                raise ValueError(
                    f"type_map is missing required atomic numbers: {missing_types_set}"
                )
            type_map: List[int] = provided_types
    
        return type_map

    
    @staticmethod
    def get_type_map(filename: str) -> List[int]:
        atoms_list: List[Atoms] = ase_read(filename=filename, index=":")
        atom_symbol_list: List[int] = []
        for atoms in atoms_list:
            for tmp_symbol in np.unique(atoms.get_atomic_numbers()):
                tmp_symbol = int(tmp_symbol)
                if tmp_symbol not in atom_symbol_list:
                    atom_symbol_list.append(tmp_symbol)
        type_map: List[int] = sorted(atom_symbol_list)
        return type_map
    
    
    def analyse_pymatgen(self,
                         structure: Structure,
                         device: torch._C.device = torch.device("cpu")):
        cell: np.ndarray = np.array(structure.lattice.matrix).astype(self.npy_float_dtype)
        types: np.ndarray = np.array([self.type_map.index(el.Z) for el in structure.species])
        cart_coords: np.ndarray = np.array(structure.cart_coords).astype(self.npy_float_dtype)
        nblist_info = Nblist.find_info4mlff(cell=cell,
                                            species=types,
                                            coords=cart_coords,
                                            rcut=self.rcut,
                                            umax_num_neigh_atoms=self.umax_num_neigh_atoms,
                                            is_cart_coord=True,
                                            pbc_xyz=self.pbc_xyz,
                                            sort=self.sort)
        return [
            torch.tensor(nblist_info[0], dtype=torch.int32, device=device).view(1,),
            torch.tensor(nblist_info[1], dtype=torch.int32, device=device).view(1, -1),
            torch.tensor(nblist_info[2], dtype=torch.int32, device=device).view(1, -1),
            torch.tensor(nblist_info[3], dtype=torch.int32, device=device).view(1, -1, self.umax_num_neigh_atoms),
            torch.tensor(nblist_info[4], dtype=self.torch_float_dtype, device=device).view(1, -1, self.umax_num_neigh_atoms, 3),
            torch.tensor(nblist_info[5], dtype=torch.int32, device=device).view(1, -1),
            torch.tensor(nblist_info[6], dtype=torch.int32, device=device).view(1,)
        ]


    def analyse_ase(self,
                    atoms: Atoms,
                    device: torch._C.device = torch.device("cpu")):
        cell: np.ndarray = atoms.cell.array.astype(self.npy_float_dtype)
        types: np.ndarray = np.array([self.type_map.index(el) for el in atoms.get_atomic_numbers()])
        cart_coords: np.ndarray = atoms.positions.astype(self.npy_float_dtype)
        nblist_info = Nblist.find_info4mlff(cell=cell,
                                            species=types,
                                            coords=cart_coords,
                                            rcut=self.rcut,
                                            umax_num_neigh_atoms=self.umax_num_neigh_atoms,
                                            is_cart_coord=True,
                                            pbc_xyz=self.pbc_xyz,
                                            sort=self.sort)
        return [
            torch.tensor(nblist_info[0], dtype=torch.int32, device=device).view(1,),
            torch.tensor(nblist_info[1], dtype=torch.int32, device=device).view(1, -1),
            torch.tensor(nblist_info[2], dtype=torch.int32, device=device).view(1, -1),
            torch.tensor(nblist_info[3], dtype=torch.int32, device=device).view(1, -1, self.umax_num_neigh_atoms),
            torch.tensor(nblist_info[4], dtype=self.torch_float_dtype, device=device).view(1, -1, self.umax_num_neigh_atoms, 3),
            torch.tensor(nblist_info[5], dtype=torch.int32, device=device).view(1, -1),
            torch.tensor(nblist_info[6], dtype=torch.int32, device=device).view(1,)
        ]


class ExtxyzUsettDataset(ExtxyzDataset):
    """Build the fixed-width samples once and keep them on one CUDA device.

    Each field is a contiguous tensor with the frame index as its first
    dimension. Individual samples are views of the cache. Treat them as
    read-only. Use a DataLoader with num_workers=0 and pin_memory=False.
    """

    def __init__(self,
                 filename: str,
                 rcut: float,
                 umax_num_neigh_atoms: int = 200,
                 pbc_xyz: Optional[List[bool]] = None,
                 sort: bool = False,
                 torch_float_dtype: torch.dtype = torch.float64,
                 has_virial: bool = False,
                 type_map: Optional[List[int]] = None,
                 *,
                 device: Optional[Union[str, torch.device]] = None):
        target = torch.device("cuda" if device is None else device)
        if target.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("ExtxyzUsettDataset requires CUDA. Use ExtxyzDataset for CPU data.")
        if umax_num_neigh_atoms <= 0:
            raise ValueError("umax_num_neigh_atoms must be positive")
        if pbc_xyz is not None and len(pbc_xyz) != 3:
            raise ValueError("pbc_xyz must contain three flags")
        super().__init__(filename, float(rcut), umax_num_neigh_atoms,
                         list(pbc_xyz) if pbc_xyz is not None else [True] * 3,
                         sort, torch_float_dtype, has_virial, type_map)
        if not self.atoms_list:
            raise ValueError(f"No structures in {filename}")
        self._fields = self._preload(target)
        self.device = self._fields[0].device

    def _preload(self, device):
        # Use the original sample builder for padding, type mapping, labels
        # and the user's exact neighbor capacity. Never resize to the maximum
        # observed degree or stack the entire dataset a second time on GPU.
        build = super().__getitem__
        first = build(0)
        fields = [torch.empty((len(self), *t.shape), dtype=t.dtype, device=device)
                  for t in first]
        sample_bytes = sum(t.numel() * t.element_size() for t in first)
        # Bound temporary host storage while grouping small tensor transfers.
        chunk = max(1, (16 * 1024**2) // sample_bytes)
        for start in range(0, len(self), chunk):
            stop = min(start + chunk, len(self))
            rows = []
            for index in range(start, stop):
                row = first if index == 0 else build(index)
                if len(row) != len(fields):
                    raise ValueError(f"Inconsistent labels in frame {index} of the dataset")
                rows.append(row)
            for dest, column in zip(fields, zip(*rows)):
                dest[start:stop].copy_(torch.stack(column), non_blocking=True)
        torch.cuda.current_stream(device).synchronize()
        return fields

    @property
    def cache_bytes(self) -> int:
        """Bytes occupied by the cached fields, excluding allocator overhead."""
        return sum(t.numel() * t.element_size() for t in self._fields)

    def __getitem__(self, index: int):
        return [field[index] for field in self._fields]
