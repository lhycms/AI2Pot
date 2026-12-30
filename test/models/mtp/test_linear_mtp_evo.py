# SPDX-License-Identifier: LGPL-3.0-only
"""Run directly on a CUDA host with the level 20 build."""
import copy

import torch

from ai2pot.models.mtp.linear_mtp import LinearMtp
from test_linear_mtp_tt import example


def check(level, virial, basis="legendre"):
    torch.manual_seed(184)
    cpu = LinearMtp([3, 8], mtp_level=level, use_tt=True, use_evo=True, evo_basis=basis,
                    fit_virial=virial, rmin=1., zbl_rmax=2., zbl_typewise_factor=0.).double()
    with torch.no_grad():
        cpu.coeffs_tensor.mul_(0.02)
    model = copy.deepcopy(cpu).cuda()
    labels, batch = example(torch.float64)
    weights = (0.3, 2., 0.4) if virial else (0.3, 2.)
    inputs = [*labels[:len(weights)], *batch]

    def evaluate(m, data):
        loss, *stats = m(*weights, *data)
        return loss, *stats, *torch.autograd.grad(loss.sum(), tuple(m.parameters()))

    ref = evaluate(cpu, [v.cpu() for v in inputs])
    result = evaluate(model, inputs)
    for x, y in zip(ref, result):
        torch.testing.assert_close(x, y.cpu(), rtol=2e-7, atol=2e-8)
    with torch.no_grad():
        scripted = torch.jit.script(model)
        predict = scripted.predict_efv_evo_tt if virial else scripted.predict_ef_evo_tt
        values = predict(*batch)
        original = cpu.predict_efv_evo_tt if virial else cpu.predict_ef_evo_tt
        for x, y in zip(original(*(v.cpu() for v in batch)), values):
            torch.testing.assert_close(x, y.cpu(), rtol=1e-8, atol=1e-8)
        direction = [torch.randn_like(p) for p in model.parameters()]
        direction = [v / v.norm() for v in direction]
        analytic = sum((g*d).sum() for g, d in zip(result[-3:], direction))
        eps = 1e-6
        def shift(amount):
            for p, d in zip(model.parameters(), direction):
                p.add_(d, alpha=amount)
        shift(eps)
        plus = model(*weights, *inputs)[0].sum()
        shift(-2*eps)
        minus = model(*weights, *inputs)[0].sum()
        numeric = (plus-minus)/(2*eps)
        torch.testing.assert_close(analytic, numeric, rtol=1e-5, atol=1e-6)
        print(level, basis, virial, cpu.alpha_moments_count, cpu.num_descriptors,
              analytic.item(), numeric.item(), flush=True)


if __name__ == "__main__":
    for level in (18, 20):
        for virial in (False, True):
            check(level, virial)
            if level == 20:
                check(level, virial, "paired")
                check(level, virial, "hybrid")
