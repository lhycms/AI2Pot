# SPDX-License-Identifier: LGPL-3.0-only
"""For a reduced CUDA build pass --max-mtp-level matching CMake."""
import argparse

import torch

from ai2pot.models.mtp.linear_mtp import LinearMtp
from ai2pot.models.mtp.nn_mtp import NNMtp


def example(dtype):
    # Unequal structure sizes, permuted ilist, an isolated atom and >2 tiles.
    counts = torch.tensor([9, 4], dtype=torch.int32)
    ilist = torch.tensor([list(reversed(range(9))), [2, 1, 3, 0] + [0]*5], dtype=torch.int32)
    degree = torch.tensor([[0, 1, 2, 31, 32, 33, 40, 64, 65], [2, 1, 1, 2]+[0]*5],
                          dtype=torch.int32)
    first = torch.randint(9, (2, 9, 65), dtype=torch.int32)
    first[1] %= 4
    coords = torch.randn(2, 9, 65, 3, dtype=dtype)
    coords /= coords.norm(dim=-1, keepdim=True)
    coords *= 1.3 + 4*torch.rand(2, 9, 65, 1, dtype=dtype)
    coords[0, 1, 0] = torch.tensor([0., 0., 2.])
    types = torch.randint(2, (2, 9), dtype=torch.int32)
    ghosts = torch.zeros(2, dtype=torch.int32)
    labels = [torch.randn(*shape, dtype=dtype) for shape in [(2,), (2, 9, 3), (2, 9)]]
    tensors = [counts, ilist, degree, first, coords, types, ghosts]
    return [x.cuda() for x in labels], [x.cuda() for x in tensors]


def compare(level, cheb, dtype, virial, model_cls):
    torch.manual_seed(123 + level)
    opts = {}
    if model_cls is NNMtp:
        opts["num_neurons"] = {2: 1, 12: 7, 16: 33, 20: 120}.get(level, 30)
    m = model_cls([3, 8], mtp_level=level, chebyshev_size=cheb, fit_virial=virial,
                  **opts, rmin=1., zbl_rmax=2., zbl_typewise_factor=0.).to("cuda", dtype)
    with torch.no_grad():
        m.coeffs_tensor.mul_(0.04)
        m.q_scaler_tensor.uniform_(0.75, 1.5)
        m.conv_energy_tensor.fill_(1.3)
        m.conv_length_tensor.fill_(0.8)
        if model_cls is LinearMtp:
            m.scaling = 0.9
    labels, batch = example(dtype)
    args = ((0.3, 2., 0.4, *labels) if virial else (0.3, 2., *labels[:2])) + tuple(batch)
    upstream = torch.tensor([0.7, -0.2], device="cuda", dtype=dtype)

    def evaluate():
        out = m(*args)
        grads = torch.autograd.grad(out[0], tuple(m.parameters()), upstream)
        return (*out, *grads)

    # Check TT's compiled bounds before invoking the legacy kernel, even
    # when the test was started without --max-mtp-level.
    m.use_tt = True
    # Ensure that all TT launches use the calling stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        got = evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    m.use_tt = False
    ref = evaluate()
    m.use_tt = True
    groups = 5 if model_cls is NNMtp else 3
    assert len(ref) == len(got) == groups + (4 if virial else 3)
    tol = 2e-10 if dtype == torch.float64 else 1e-4
    errors = []
    for old, new in zip(ref, got):
        errors.append(float((old - new).abs().max()))
        torch.testing.assert_close(old, new, atol=tol, rtol=tol)
    print(level, cheb, dtype, virial, errors, flush=True)
    if level == 16 and virial and dtype == torch.float64:
        # Independent directional finite difference on all parameter groups.
        with torch.no_grad():
            direction = [torch.randn_like(x) for x in m.parameters()]
            direction = [x / x.norm() for x in direction]
            analytic = sum((x*y).sum() for x, y in zip(got[-groups:], direction))
            eps = 1e-5
            def shift(amount):
                for p, d in zip(m.parameters(), direction):
                    p.add_(d, alpha=amount)
            shift(eps)
            plus = m(*args)[0] @ upstream
            shift(-2*eps)
            minus = m(*args)[0] @ upstream
            shift(eps)
            numeric = (plus - minus) / (2*eps)
            print("directional derivative", analytic.item(), numeric.item())
            torch.testing.assert_close(analytic, numeric, rtol=1e-6, atol=1e-7)


def run_suite(max_level=None, model_cls=LinearMtp):
    cases = {2: 4, 12: 6, 16: 8, 18: 8, 20: 10}
    if max_level is not None:
        if max_level < max(cases):
            # Do not call the reference kernel with a model above its
            # compiled array bounds. TT must reject it before launch.
            labels, batch = example(torch.float32)
            too_large = model_cls([3, 8], mtp_level=max_level + 2, use_tt=True).cuda()
            try:
                too_large(1., 1., *labels[:2], *batch)
            except RuntimeError as exc:
                assert f"MAX_MTP_LEVEL={max_level} " in str(exc)
                print("rejected oversized model:", exc, flush=True)
            else:
                raise AssertionError("TT accepted a model above the compiled limit")
            cases.setdefault(max_level, 8)
        cases = {level: size for level, size in cases.items() if level <= max_level}
    for dtype in (torch.float64, torch.float32):
        for level, cheb in cases.items():
            for virial in (False, True):
                compare(level, cheb, dtype, virial, model_cls)
    m = model_cls([3, 8], mtp_level=max(cases), use_tt=True)
    assert torch.jit.script(m).predict_ef is not None
    try:
        m(*([torch.empty(0)]*11))
    except RuntimeError as exc:
        assert "requires CUDA" in str(exc)
    else:
        raise AssertionError("TT must not silently use the CPU reference")


def test_linear_mtp_tt():
    run_suite()


def test_nnmtp_tt():
    run_suite(model_cls=NNMtp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-mtp-level", type=int)
    parser.add_argument("--nnmtp", action="store_true")
    args = parser.parse_args()
    run_suite(args.max_mtp_level, NNMtp if args.nnmtp else LinearMtp)
