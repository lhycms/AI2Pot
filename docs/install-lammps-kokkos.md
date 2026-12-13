[Back to README](../README.md) | [Wheel install](install-wheel.md) | [Source install](install-source.md) | [LAMMPS interface](install-lammps.md) | **Kokkos pair**

# Install the `ai2pot_rt/kk` Kokkos pair in LAMMPS

`pair_style ai2pot_rt/kk` runs MTP, NNMTP or NEP inference on the LAMMPS
Kokkos CUDA backend (the engine dispatches on the model type).
It requires an AI2POT-MTP, AI2POT-NNMTP or AI2POT-NEP model, a CUDA GPU, and a
Kokkos-enabled LAMMPS.

## Install AI2Pot-lammps-kokkos

1. Copy the AI2Pot Kokkos interface and build files into the LAMMPS source directory:

```bash
$ cp AI2Pot/interface/lammps/AI2POT_RT/pair_ai2pot_rt_kokkos.h lammps/src
$ cp AI2Pot/interface/lammps/AI2POT_RT/pair_ai2pot_rt_kokkos.cpp lammps/src
$ cp AI2Pot/interface/lammps/AI2POT_RT/ai2pot_rt_lmp_api.h lammps/src
$ cp AI2Pot/interface/lammps/Makefile.mpi_rt_kk lammps/src/MAKE/
$ cp AI2Pot/interface/lammps/ai2pot_rt_kk.mk lammps/src/MAKE/
```

> If the LAMMPS tree was used with an older AI2POT_RT build, first remove
> stale copies of the deleted host-neighbor pair (`pair_ai2pot_rt.cpp/.h`).
> LAMMPS compiles every `pair_*.cpp` in `src/`, and the old host-neighbor
> variant references C API functions that no longer exist, so the build fails
> with undefined-identifier errors. Only the `pair_ai2pot_rt_kokkos.*` files
> belong in `src/`.

2. Build LAMMPS with the Kokkos package:

```bash
$ cd lammps/src
$ make yes-kokkos
$ make -j 16 mpi_rt_kk AI2POT_ROOT=$(python -c "import ai2pot, os; print(os.path.dirname(ai2pot.__file__))")
```

`Makefile.mpi_rt_kk` is set up for Ada89 + Intel MPI; adjust `KOKKOS_ARCH` and
`MPI_INC`/`MPI_LIB` for your GPU and MPI. `_GLIBCXX_USE_CXX11_ABI=0` is required
to match the PyTorch wheels.

## AI2Pot-RT pair style usage

```txt
pair_style ai2pot_rt/kk ./ai2pot_libtorch.pt
pair_coeff * * Ge Sb Te
```

The pair uses a full neighbor list; `newton off` is required by Kokkos with
`neigh full`.

## Run `lmp_mpi_rt_kk`

Single GPU:

```bash
$ lmp_mpi_rt_kk -k on g 1 -sf kk -pk kokkos neigh full -in in.mtp
```

One MPI rank per GPU:

```bash
$ mpirun -np 2 lmp_mpi_rt_kk -k on g 2 -sf kk -pk kokkos neigh full -in in.mtp
```
