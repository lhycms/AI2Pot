# SPDX-License-Identifier: LGPL-3.0-only
"""Compare both NEP CUDA training losses with the original implementation."""
import torch

from ai2pot.models.nep.nep import Nep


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
    coords[0, 2, 0] = torch.tensor([0., 4., 0.])
    coords[0, 2, 1] = torch.tensor([5., 0., 0.])
    types = torch.randint(2, (2, 9), dtype=torch.int32)
    ghosts = torch.zeros(2, dtype=torch.int32)
    labels = [torch.randn(*shape, dtype=dtype) for shape in [(2,), (2, 9, 3), (2, 9)]]
    tensors = [counts, ilist, degree, first, coords, types, ghosts]
    return [x.cuda() for x in labels], [x.cuda() for x in tensors]


def compare(shape, dtype, virial):
    nr, na, lmax, cheb, neurons = shape
    torch.manual_seed(123 + lmax)
    wide = shape == (4, 4, 4, 8, 30) and dtype == torch.float32
    m = Nep([3, 8, 40, 57] if wide else [3, 8], n_radial_basis=nr, n_angular_basis=na, l_max=lmax,
            chebyshev_size=cheb, num_neurons=neurons, fit_virial=virial,
            rmax_radial=5., rmax_angular=4., zbl_rmax=2., zbl_typewise_factor=0.).to("cuda", dtype)
    with torch.no_grad():
        m.coeffs_tensor.mul_(0.25)
        m.q_scaler_tensor.uniform_(0.75, 1.5)
        m.conv_energy_tensor.fill_(1.3)
        m.conv_length_tensor.fill_(0.8)
    labels, batch = example(dtype)
    if wide:
        batch[5].random_(4)
        # Cross the 96-edge tile boundary and exercise the reverse refill.
        batch[3] = batch[3].repeat(1, 1, 2)
        batch[4] = batch[4].repeat(1, 1, 2, 1)
        batch[2][0, -3:] = torch.tensor([95, 96, 97], device="cuda")
    args = ((0.3, 2., 0.4, *labels) if virial else (0.3, 2., *labels[:2])) + tuple(batch)
    upstream = torch.tensor([0.7, -0.2], device="cuda", dtype=dtype)

    def evaluate():
        out = m(*args)
        grads = torch.autograd.grad(out[0], tuple(m.parameters()), upstream)
        return (*out, *grads)

    assert not m.use_tt
    ref = evaluate()
    m.use_tt = True
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        got = evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    assert len(ref) == len(got) == (9 if virial else 8)
    tol = 2e-10 if dtype == torch.float64 else 1e-4
    errors = []
    for old, new in zip(ref, got):
        errors.append(float((old - new).abs().max()))
        torch.testing.assert_close(old, new, atol=tol, rtol=tol)
    print(shape, dtype, virial, errors, flush=True)
    if shape == (4, 4, 4, 8, 30) and dtype == torch.float64:
        # Independent finite differences, separating radial and angular coefficients.
        with torch.no_grad():
            for (name, p), grad in zip(m.named_parameters(), got[-5:]):
                for part in range(2 if name == "coeffs_tensor" else 1):
                    direction = torch.randn_like(p)
                    if name == "coeffs_tensor":
                        rows = direction.view(-1, nr+na, cheb)
                        if part == 0:
                            rows[:, nr:] = 0
                        else:
                            rows[:, :nr] = 0
                    direction /= direction.norm()
                    analytic = grad @ direction
                    eps = 1e-5
                    saved = p.clone()
                    p.copy_(saved + eps*direction)
                    plus = m(*args)[0] @ upstream
                    p.copy_(saved - eps*direction)
                    minus = m(*args)[0] @ upstream
                    p.copy_(saved)
                    numeric = (plus - minus) / (2*eps)
                    print("directional derivative", name, part, analytic.item(), numeric.item())
                    torch.testing.assert_close(analytic, numeric, rtol=1e-6, atol=1e-7)


def test_nep_tt():
    cases = [(2, 0, 0, 4, 1), (3, 2, 1, 6, 7), (3, 3, 2, 8, 33),
             (5, 3, 3, 9, 31), (4, 4, 4, 8, 30), (20, 12, 4, 20, 120)]
    for dtype in (torch.float64, torch.float32):
        for shape in cases:
            for virial in (False, True):
                compare(shape, dtype, virial)
    m = Nep([3, 8], use_tt=True)
    assert torch.jit.script(m).predict_ef is not None
    try:
        m(*([torch.empty(0)]*11))
    except RuntimeError as exc:
        assert "requires CUDA" in str(exc)
    else:
        raise AssertionError("TT should reject CPU inputs")


if __name__ == "__main__":
    test_nep_tt()
