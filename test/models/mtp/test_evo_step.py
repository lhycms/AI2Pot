# SPDX-License-Identifier: LGPL-3.0-only
import copy
import torch
from ai2pot.models.mtp.graph_training import LinearMtpGraph
from ai2pot.models.mtp.linear_mtp import LinearMtp
from ai2pot.trainer._evo_step import EvoStep, _compute, mtpr_evo
from test_linear_mtp_tt import example


def check(level, width=64, basis="legendre"):
    torch.manual_seed(42)
    m = LinearMtp([3, 8], mtp_level=level, fit_virial=True, use_evo=True, use_tt=True, evo_basis=basis,
                  rmin=1., zbl_rmax=2., zbl_typewise_factor=0.).cuda()
    with torch.no_grad():
        m.coeffs_tensor.mul_(0.02)
    labels, batch = example(torch.float32)
    batch[2].clamp_max_(width)
    data = [*batch, *labels]
    models = [m, copy.deepcopy(m)]
    opts = [torch.optim.AdamW(x.parameters(), lr=0.0001, fused=True, capturable=True)
            for x in models]
    graphs = [LinearMtpGraph(x, data, 1, collect_metrics=True, defer_grad_check=True)
              for x in models]
    w = torch.tensor([1., 3., .1], device='cuda')
    idx = torch.tensor([0], device='cuda')
    for g, o in zip(graphs, opts):
        g.step(idx, w, o)
    fast = EvoStep(graphs[1], opts[1])
    torch.testing.assert_close(graphs[1].weights, w, rtol=0, atol=0)
    if mtpr_evo is not None:
        # Check gradients before clipping, including the padded/permuted
        # frames, ZBL and the path used beyond the one-tile boundary.
        g = graphs[1]
        worst = 0.
        for frame in range(2):
            sample = [x[frame:frame+1] for x in g.data]
            loss, stats, grads = g._loss.compute(sample)
            l, s, gs = _compute(g._loss, sample, fast.plan, w)
            for got, ref in zip([l, s[:3], *gs], [loss, stats[:3], *grads]):
                torch.testing.assert_close(got, ref, rtol=2e-4, atol=2e-5)
                worst = max(worst, (got-ref).abs().max().item())
        print("LOSS_GRAD", level, basis, width, worst)
    for i in range(10):
        idx.fill_(i%2)
        graphs[0].step(idx, w, opts[0])
    controls = torch.tensor([[1., 3., .1, .0001, i%2] for i in range(10)], pin_memory=True)
    fast.run(controls[:9])
    fast.run(controls[9:])
    for a,b in zip(*[m.parameters() for m in models]):
        print(level, 'parameter max error', (a-b).abs().max().item())
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
        for key in ('exp_avg','exp_avg_sq','step'):
            torch.testing.assert_close(opts[0].state[a][key], opts[1].state[b][key],
                                       rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(graphs[0].totals, graphs[1].totals, rtol=1e-4,atol=1e-5)
    before = [p.detach().clone() for p in models[1].parameters()]
    bad = controls[:2].clone()
    bad[0, 0] = float('nan')
    fast.run(bad)
    assert graphs[1].found_inf.item()
    for a,b in zip(before,models[1].parameters()):
        assert torch.equal(a,b)


if __name__ == '__main__':
    check(18)
    check(20)
    check(20, basis="paired")
    check(20, basis="hybrid")
    check(18, 65)
