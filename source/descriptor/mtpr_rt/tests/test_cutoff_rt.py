"""MTP CUDA regression for neighbours within a few float32 ulps of rmax.

Set AI2POT_PATH to the source checkout and run this file with Python.
"""
import copy
import os
from pathlib import Path
import runpy

import torch


@torch.no_grad()
def test_cutoff_rt():
    root = Path(os.environ["AI2POT_PATH"])
    helpers = runpy.run_path(str(root / "test/models/mtp/test_linear_mtp_rt.py"))
    torch.manual_seed(18)
    for level in (16, 18):
        model = helpers["_build_random_model"](
            level, True, torch.float32, torch.device("cuda"), [32, 51, 52]
        )
        # Near the double zero of the switch derivative the expanded FP32
        # reference loses significant digits. Promote the same weights and
        # rounded input vectors before evaluating the non-RT reference.
        reference = copy.deepcopy(model).double()
        for count in (24, 48):  # cached neighbours and dense fallback
            args = helpers["_make_synthetic_inputs"](512, num_neighbors=count)
            vectors = args[4][:, :, :count]
            vectors[:] = vectors / vectors.norm(dim=-1, keepdim=True) * model.rmax
            for rotation in range(3):
                # Permuting axes changes the rounding of the sum of squares.
                vectors[:] = vectors.roll(1, dims=-1)
                args64 = [x.double() if x.is_floating_point() else x for x in args]
                for method in ("predict_efv", "predict_ef"):
                    expected = getattr(reference, method)(*args64)
                    actual = getattr(model, method + "_rt")(*args)
                    assert len(actual) == len(expected)
                    for key, ref, got in zip("EFV", expected, actual):
                        error = (got.double() - ref).abs().max().item()
                        print(level, count, rotation, method, key, error)
                        # Total energy includes the sum of 512 type biases.
                        tol = 1e-3 if key == "E" else 1e-8
                        torch.testing.assert_close(got.double(), ref, atol=tol, rtol=tol)


if __name__ == "__main__":
    test_cutoff_rt()
