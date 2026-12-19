"""Exercise the CUDA neighbour stages without rebuilding after cutoff crossings.

Set AI2POT_PATH to the source checkout with a CUDA build, or pass the path to
libai2pot_rt_lammps.so on the command line.
"""
import ctypes as ct
import os
from pathlib import Path
import sys

import torch


def check_skin(library, transposed):
    pack = library.ai2pot_rt_pack_candidates_launcher
    build = library.ai2pot_rt_compact_rcs_launcher
    ptr, integer, real = ct.c_void_p, ct.c_int, ct.c_float
    pack.argtypes = [ptr]*6 + [integer, integer, ptr, integer, integer, integer, ptr]
    build.argtypes = [ptr]*7 + [integer, integer, real, real, ptr]
    pack.restype = build.restype = None

    device = torch.device("cuda")
    stream = torch.cuda.current_stream().cuda_stream
    counts = torch.tensor([0, 1, 31, 32, 33, 48, 49, 65, 200], dtype=torch.int32, device=device)
    n, width = len(counts), 200
    # Model rows are indexed by centre, not by the order of the Kokkos rows.
    ilist = torch.arange(n-1, -1, -1, dtype=torch.int32, device=device)
    ids = torch.arange(n, n+width, dtype=torch.int32, device=device)
    neighbors = (ids | (1 << 30)).repeat(n, 1)
    if transposed:
        neighbors = neighbors.T.contiguous().T
    x = torch.zeros((n+width, 3), dtype=torch.float64, device=device)
    x[n:, 0] = 5.25  # All candidates start in the skin of a 5 Å potential.
    centers = torch.empty_like(ilist)
    candidates = torch.empty((n, width), dtype=torch.int32, device=device)
    sizes = torch.empty_like(counts)
    active = torch.empty_like(candidates)
    num = torch.empty_like(sizes)
    vectors = torch.empty((n, width, 3), dtype=torch.float32, device=device)

    pack(centers.data_ptr(), sizes.data_ptr(), candidates.data_ptr(),
         ilist.data_ptr(), counts.data_ptr(), neighbors.data_ptr(),
         *neighbors.stride(), x.data_ptr(), n, width, (1 << 30)-1, stream)
    assert torch.equal(centers, ilist)
    assert torch.equal(sizes, counts.flip(0))

    # Mix entrants and exits across warp boundaries, then empty and refill.
    for phase in ("none", "even", "odd", "all", "none", "boundary"):
        x[n:, 0] = 5.25
        if phase in ("even", "odd"):
            x[n+int(phase == "odd")::2, 0] = 4.75
        elif phase == "all":
            x[n:, 0] = 4.75
        elif phase == "boundary":
            x[n:, 0] = 5.0
        build(vectors.data_ptr(), num.data_ptr(), active.data_ptr(), x.data_ptr(),
              centers.data_ptr(), sizes.data_ptr(), candidates.data_ptr(),
              n, width, 2.0, 10.0, stream)
        for center, size in enumerate(counts.flip(0).tolist()):
            row = candidates[center, :size]
            assert torch.equal(row.sort().values, ids[:size])
            expected = row[x[row.long(), 0] <= 5.0]
            count = num[center].item()
            assert count == len(expected), (phase, center, count, len(expected))
            assert torch.equal(active[center, :count], expected)
            assert torch.equal(vectors[center, :count], 2 * x[expected.long()].float())


def test_lammps_skin(path=None):
    if path is None:
        path = Path(os.environ["AI2POT_PATH"]) / "source/build/lib/descriptor/mtpr_rt/libai2pot_rt_lammps.so"
    library = ct.CDLL(str(Path(path).resolve()))
    for transposed in (False, True):
        check_skin(library, transposed)


if __name__ == "__main__":
    test_lammps_skin(sys.argv[1] if len(sys.argv) > 1 else None)
    print("Passed both layouts, 9 row sizes and 6 phases per layout")
