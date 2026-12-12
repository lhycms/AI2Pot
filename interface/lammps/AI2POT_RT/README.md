# AI2POT_RT — Kokkos LAMMPS pair for the mtpr_rt operator

User-facing installation and usage guide: `docs/install-lammps-kokkos.md`.

`pair_style ai2pot_rt/kk <model.pt>` runs MTP inference through
`source/descriptor/mtpr_rt` on the Kokkos CUDA backend, consuming the
device-side full neighbor list of `NeighborKokkos` directly.

This is the only pair provided by this package (there is no host-neighbor
variant). It is intended as the AI-optimized, maximum-throughput path; the
`ai2pot` pair in `interface/lammps/AI2POT/` remains the hand-maintained,
interpretability-first reference.

Usage:

```txt
pair_style ai2pot_rt ./model.pt     # -sf kk selects ai2pot_rt/kk
pair_coeff * * Ge Sb Te
```

```bash
lmp_mpi_rt_kk -k on g 1 -sf kk -pk kokkos neigh full -in in.mtp
```

What it does:

- requests a full Kokkos device neighbor list (`REQ_FULL` +
  `set_kokkos_device`);
- converts the Kokkos CSR list into the padded mtpr_rt layout (closest 48
  neighbors first) only when LAMMPS rebuilds its list, using the explicit
  atom/neighbor strides so either Kokkos memory layout works;
- rebuilds the padded relative-coordinate tensor on the device every step and
  calls the mtpr_rt CUDA operator directly (no TorchScript dispatch, no
  per-step normalization allocation);
- adds model forces into the Kokkos device force array.

`AI2POT-MTP`, `AI2POT-NNMTP` and `AI2POT-NEP` TorchScript models are supported
(NNMTP/NEP use the `nnmtp_rt`/`nep_rt` operators; the pair and engine dispatch
automatically on the model type). A CUDA device is required, and the LAMMPS
pair itself does not include torch headers. All torch code lives in
`libai2pot_rt_lammps.so`.

## Ghost forces (newton off)

Kokkos requires `newton off` with full neighbor lists, so LAMMPS clears ghost
forces only for local atoms and never returns ghost forces to their owners.
The MTP kernel distributes cross terms to neighboring atoms (including
periodic images). `ai2pot_rt/kk` therefore

1. zeroes ghost force accumulators before each force evaluation, and
2. returns ghost-image forces to their owners:
   - single MPI rank: folded on the device with `atomicAdd`, using an
     atom-tag → local-index map rebuilt with the neighbor list (no per-step
     host round trip);
   - multiple MPI ranks: published to the host and summed with LAMMPS'
     standard reverse communication (`comm_reverse = 3`), then copied back to
     the device for the Kokkos integrator. The reverse-comm'd ghost slots are
     overwritten by the next force evaluation.

The pair follows the standard Kokkos protocol (`sync(execution_space,
datamask_read)` on entry, `modified(execution_space, F_MASK)` on exit), so it
works with the default `auto_sync` mode and with `auto_sync 0`:

```bash
mpirun -np N lmp_mpi_rt_kk -k on g N -sf kk -pk kokkos neigh full -in in.mtp
```

Each MPI rank runs on one GPU (`Kokkos` maps local ranks to its device). With
the MPICH build used here Kokkos disables GPU-aware MPI, so the reverse
communication is host-staged. Per-atom energy/virial are not supported. The
pair reports the analytic MTP virial (`no_virial_fdotr_compute = 1`).

## Build

The engine (`ai2pot_rt_lmp_engine.cc`, `ai2pot_rt_lmp_kernels.cu`) lives in
`source/descriptor/mtpr_rt/lammps/` and is compiled and installed by the
regular ai2pot build; this LAMMPS package only contains the pair and the C API
header.

1. Install AI2Pot (this builds `libai2pot_rt_lammps.so` together with the
   mtpr_rt operator and installs it into the package's `_lib`):

   ```bash
   pip install /path/to/AI2Pot
   # or, for development: pip install -e /path/to/AI2Pot --no-build-isolation
   ```

2. The Kokkos package installs files into the LAMMPS source tree, so use a
   separate copy of the tree:

   ```bash
   cp -a /path/to/lammps /path/to/lammps-kokkos
   cd /path/to/lammps-kokkos/src
   make yes-kokkos

   cp /path/to/AI2Pot/interface/lammps/AI2POT_RT/pair_ai2pot_rt_kokkos.* \
      /path/to/AI2Pot/interface/lammps/AI2POT_RT/ai2pot_rt_lmp_api.h .
   cp /path/to/AI2Pot/interface/lammps/Makefile.mpi_rt_kk \
      /path/to/AI2Pot/interface/lammps/ai2pot_rt_kk.mk MAKE/

   make -j32 mpi_rt_kk \
     KOKKOS_PATH=/path/to/lammps-kokkos/lib/kokkos \
     AI2POT_ROOT=/path/to/site-packages/ai2pot
   ```

   `ai2pot_rt_kk.mk` links `-lai2pot_rt_lammps` and `-lclmp_calculator` from
   `$(AI2POT_ROOT)/_lib`; the latter transitively loads
   `libmtpr_bind_cpu/cuda.so`, which register the `mtpr::*` torch operators
   referenced by the TorchScript model.

The machine makefile targets `Ada89` and drives MPI through `nvcc_wrapper`
directly (needed for Intel MPI, whose wrapper rejects `nvcc_wrapper` as a
sub-compiler); adjust `KOKKOS_ARCH` and the `MPI_INC`/`MPI_LIB` paths for
other toolchains.

`_GLIBCXX_USE_CXX11_ABI=0` is applied to all LAMMPS/Kokkos objects to match
the PyTorch wheels. Mixing ABIs corrupts the heap inside `torch::jit::load`
(observed as `munmap_chunk(): invalid pointer`).
