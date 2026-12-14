"""Consistency and benchmark checks for the nep_rt CUDA extension.

Run on a CUDA machine with AI2POT_PATH pointing to the source tree:

    python test/models/nep/test_nep_rt.py

Set RUN_LARGE_SCALE=1 to additionally benchmark a synthetic 3,400,000-atom
system.

The script has three parts:
1. consistency: predict_ef/predict_efv vs predict_ef_rt/predict_efv_rt
   on random NEP models (two architecture presets, float32/float64, virial
   on/off);
2. size scaling: 200 ... 40,824 atoms from a real Ge-Sb-Te system;
3. optional large-scale run: 3,400,000 atoms with synthetic neighbor tensors.
"""

import os
from typing import List

import numpy as np
import torch
from ase import Atoms
from ase.io import read
from pymatgen.core import Structure

import ai2pot.fromcc
from ai2pot.models.nep.nep import Nep
from ai2pot.utils import MlffInput


TEST_FILES_DIR = os.path.join(os.getenv("AI2POT_PATH", "."), "test", "test_data")
POSCAR_PATH = os.path.join(TEST_FILES_DIR, "POSCARs", "POSCAR")
DATA_PATH = os.path.join(os.getenv("AI2POT_PATH", "."),
                         "interface", "lammps", "test_accuracy", "data.gst")


def _build_random_model(torch_float_dtype: torch.dtype,
                        device: torch.device,
                        type_map: List[int],
                        n_radial_basis: int = 6,
                        n_angular_basis: int = 4,
                        l_max: int = 4,
                        chebyshev_size: int = 8,
                        rmax_radial: float = 5.0,
                        rmax_angular: float = 4.0,
                        fit_virial: bool = False,
                        zbl_rmax: float = 0.0) -> Nep:
    model = Nep(type_map=type_map,
                umax_num_neigh_atoms=200,
                fit_virial=fit_virial,
                n_radial_basis=n_radial_basis,
                n_angular_basis=n_angular_basis,
                l_max=l_max,
                chebyshev_size=chebyshev_size,
                num_neurons=30,
                rmax_radial=rmax_radial,
                rmax_angular=rmax_angular,
                zbl_rmax=zbl_rmax,
                zbl_typewise_factor=0.7)
    model.to(device=device, dtype=torch_float_dtype)
    model.q_scaler_tensor.copy_(model.q_scaler_tensor.abs() + 0.5)
    return model


def _build_inputs(model: Nep, structure: Structure, device: torch.device):
    builder = MlffInput(type_map=model.type_map_tensor.tolist(),
                        rcut=model.rmax,
                        umax_num_neigh_atoms=model.umax_num_neigh_atoms,
                        dtype=model.coeffs_tensor.dtype,
                        device=device)
    return builder.analyse_pymatgen(structure)


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.detach().cpu() - b.detach().cpu()).abs().max().item()


def check_consistency(torch_float_dtype: torch.dtype,
                      rtol: float,
                      atol: float,
                      fit_virial: bool,
                      n_radial_basis: int,
                      n_angular_basis: int,
                      l_max: int,
                      chebyshev_size: int,
                      zbl_rmax: float = 0.0) -> None:
    device = torch.device("cuda")
    type_map = [75, 41, 16, 34]
    model = _build_random_model(torch_float_dtype,
                                device,
                                type_map,
                                n_radial_basis=n_radial_basis,
                                n_angular_basis=n_angular_basis,
                                l_max=l_max,
                                chebyshev_size=chebyshev_size,
                                fit_virial=fit_virial,
                                zbl_rmax=zbl_rmax)
    structure = Structure.from_file(POSCAR_PATH)
    inputs = _build_inputs(model, structure, device)

    with torch.no_grad():
        reference = model.predict_efv(*inputs) if fit_virial else model.predict_ef(*inputs)
        candidate = model.predict_efv_rt(*inputs) if fit_virial else model.predict_ef_rt(*inputs)

    names = ["energy", "force", "virial"] if fit_virial else ["energy", "force"]
    max_diffs = {}
    for name, ref, cand in zip(names, reference, candidate):
        max_diff = _max_abs_diff(ref, cand)
        max_rel = ((ref - cand).abs() / (ref.abs() + 1e-12)).max().item()
        max_diffs[name] = (max_diff, max_rel)
        assert torch.allclose(ref, cand, rtol=rtol, atol=atol), (
            f"[n_rad={n_radial_basis} n_ang={n_angular_basis} l_max={l_max} "
            f"cheb={chebyshev_size} fit_virial={fit_virial} zbl={zbl_rmax} "
            f"dtype={torch_float_dtype}] {name} max abs diff {max_diff:.3e}, "
            f"max rel diff {max_rel:.3e} exceed rtol={rtol:.1e}, atol={atol:.1e}"
        )
    print(f"  consistency n_rad={n_radial_basis} n_ang={n_angular_basis} "
          f"l_max={l_max} cheb={chebyshev_size} fit_virial={fit_virial} "
          f"zbl={zbl_rmax} dtype={str(torch_float_dtype).split('.')[-1]}: {max_diffs}")


def check_all_consistency() -> None:
    print("=== consistency checks ===")
    configs = (
        (6, 4, 4, 8),    # test/models/nep/test_nep.py preset
        (7, 5, 4, 9),    # lightning_logs/nep checkpoint preset
    )
    for (n_radial_basis, n_angular_basis, l_max, chebyshev_size) in configs:
        for fit_virial in (True, False):
            for torch_float_dtype, rtol, atol in ((torch.float64, 1e-8, 1e-10),
                                                  (torch.float32, 1e-3, 1e-3)):
                check_consistency(torch_float_dtype, rtol, atol, fit_virial,
                                  n_radial_basis, n_angular_basis, l_max,
                                  chebyshev_size)
    # ZBL coverage (float32).
    check_consistency(torch.float32, 1e-3, 1e-3, True, 6, 4, 4, 8, zbl_rmax=2.0)


def _benchmark_callable(fn, n_repeats: int, n_warmup: int = 3):
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]
    for ii in range(n_repeats):
        starts[ii].record()
        fn()
        ends[ii].record()
    torch.cuda.synchronize()
    times = np.array([start.elapsed_time(end) for start, end in zip(starts, ends)])
    return times.mean(), times.std(), np.median(times), times.min()


def _make_200_atom_cell(base_atoms: Atoms) -> Atoms:
    atoms = base_atoms.copy()
    rng = np.random.default_rng(7)
    positions = [atom.position for atom in atoms]
    while len(atoms) < 200:
        pos = rng.random(3) @ atoms.cell.array
        if min(np.linalg.norm(pos - other) for other in positions) > 1.8:
            atoms = atoms + Atoms("Ge", positions=[pos])
            positions.append(pos)
    atoms.set_cell(base_atoms.cell)
    atoms.set_pbc(True)
    return atoms


def _make_synthetic_inputs(num_atoms: int,
                           num_neighbors: int = 24,
                           umax_num_neigh_atoms: int = 200,
                           device: torch.device = torch.device("cuda"),
                           chunk_size: int = 200000):
    binum = torch.tensor([num_atoms], dtype=torch.int32, device=device)
    bilist = torch.arange(num_atoms, dtype=torch.int32, device=device).unsqueeze(0)
    bnumneigh = torch.full((1, num_atoms), num_neighbors, dtype=torch.int32, device=device)
    bfirstneigh = torch.empty((1, num_atoms, umax_num_neigh_atoms), dtype=torch.int32, device=device)
    brcs = torch.empty((1, num_atoms, umax_num_neigh_atoms, 3), dtype=torch.float32, device=device)
    offsets = torch.arange(1, umax_num_neigh_atoms + 1, dtype=torch.int32, device=device)
    atom_index = torch.arange(num_atoms, dtype=torch.int32, device=device)
    for start in range(0, num_atoms, chunk_size):
        stop = min(start + chunk_size, num_atoms)
        bfirstneigh[0, start:stop] = (atom_index[start:stop, None] + offsets[None, :]) % num_atoms
        vecs = torch.randn(stop - start, num_neighbors, 3, device=device)
        vecs = vecs / vecs.norm(dim=-1, keepdim=True)
        dist = 1.5 + 3.0 * torch.rand(stop - start, num_neighbors, 1, device=device)
        brcs[0, start:stop, :num_neighbors, :] = vecs * dist
        del vecs, dist
    btypes = torch.randint(0, 3, (1, num_atoms), dtype=torch.int32, device=device)
    bnghost = torch.zeros(1, dtype=torch.int32, device=device)
    return [binum, bilist, bnumneigh, bfirstneigh, brcs, btypes, bnghost]


def _benchmark_inputs(model: Nep, inputs, label: str, n_repeats: int) -> float:
    num_atoms = int(inputs[0].sum().item())
    with torch.no_grad():
        mean_efv, std_efv, _, _ = _benchmark_callable(lambda: model.predict_efv(*inputs), n_repeats)
        mean_efv_rt, std_efv_rt, _, _ = _benchmark_callable(lambda: model.predict_efv_rt(*inputs), n_repeats)
        mean_ef, std_ef, _, _ = _benchmark_callable(lambda: model.predict_ef(*inputs), n_repeats)
        mean_ef_rt, std_ef_rt, _, _ = _benchmark_callable(lambda: model.predict_ef_rt(*inputs), n_repeats)
    speedup_efv = mean_efv / mean_efv_rt
    speedup_ef = mean_ef / mean_ef_rt
    print(f"  {label:18s} atoms={num_atoms:8d}  "
          f"EFV {mean_efv:9.3f} +/- {std_efv:6.3f} -> {mean_efv_rt:8.3f} +/- {std_efv_rt:5.3f} ms "
          f"({speedup_efv:5.2f}x) | "
          f"EF {mean_ef:9.3f} -> {mean_ef_rt:8.3f} ms ({speedup_ef:5.2f}x)")
    assert speedup_efv > 1.0 and speedup_ef > 1.0, "nep_rt must be faster at every measured size"
    return speedup_efv


def run_scaling_benchmark(include_large: bool = False) -> None:
    print("=== scaling benchmark ===")
    device = torch.device("cuda")
    model = _build_random_model(torch.float32,
                                device,
                                [32, 51, 52],
                                n_radial_basis=7,
                                n_angular_basis=5,
                                l_max=4,
                                chebyshev_size=8,
                                rmax_radial=6.0,
                                rmax_angular=6.0)
    base_atoms = read(DATA_PATH, format="lammps-data", Z_of_type={1: 32, 2: 51, 3: 52})
    builder_type_map = model.type_map_tensor.tolist()

    def build(ase_atoms):
        builder = MlffInput(type_map=builder_type_map,
                            rcut=model.rmax,
                            umax_num_neigh_atoms=model.umax_num_neigh_atoms,
                            dtype=torch.float32,
                            device=device)
        return builder.analyse_ase(ase_atoms)

    speedups = {}
    speedups["200"] = _benchmark_inputs(
        model, build(_make_200_atom_cell(base_atoms)), "200 atoms", 50)
    for repeat in (2, 3, 6, 10):
        supercell = base_atoms.repeat((repeat, repeat, repeat))
        label = f"{repeat}x{repeat}x{repeat} cell"
        speedups[str(len(supercell))] = _benchmark_inputs(model, build(supercell), label, 30)

    if include_large:
        speedups["3400000"] = _benchmark_inputs(model, _make_synthetic_inputs(3400000),
                                                "synthetic 3.4M", 3)

    peak = max(speedups.values())
    print(f"  peak EFV speedup: {peak:.2f}x")
    print("  speedups: " + ", ".join(f"{k}: {v:.2f}x" for k, v in speedups.items()))


if __name__ == "__main__":
    check_all_consistency()
    run_scaling_benchmark(include_large=(os.getenv("RUN_LARGE_SCALE", "0") == "1"))
