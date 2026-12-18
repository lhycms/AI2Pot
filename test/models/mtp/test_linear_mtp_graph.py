# SPDX-License-Identifier: LGPL-3.0-only
"""Compare repeated graph replays to eager TT, including EMA and tail batches."""
import copy

import torch

from ai2pot.models.mtp.graph_training import LinearMtpGraph
from ai2pot.models.mtp.linear_mtp import LinearMtp
from test_linear_mtp_tt import example


def check(dtype, virial):
    torch.manual_seed(283)
    labels, features = example(dtype)
    data = [torch.cat((x, x[:1])) for x in (*features, *labels)]
    m = LinearMtp([3, 8], mtp_level=18, fit_virial=virial, use_tt=True,
                  rmin=1., zbl_rmax=2.).to("cuda", dtype)
    with torch.no_grad():
        m.coeffs_tensor.mul_(0.04)
        m.q_scaler_tensor.uniform_(0.75, 1.5)
    ref = copy.deepcopy(m)
    graph = LinearMtpGraph(m, data, 2)
    ema = None
    tol = 1e-4 if dtype == torch.float32 else 2e-10
    for i, ids in enumerate(([1, 0], [2], [0, 2], [1])):
        idx = torch.tensor(ids, device='cuda')
        weights = (.5 + i, 2. / (1 + i), .3)
        batch = [x.index_select(0, idx) for x in data]
        ref.zero_grad(set_to_none=True)
        count = 3 if virial else 2
        loss = ref(*weights[:count], *batch[7:7+count], *batch[:7])[0]
        loss.mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1e10, error_if_nonfinite=True)
        ema = norm if ema is None else .9*ema + .1*norm
        torch.nn.utils.clip_grad_norm_(ref.parameters(), ema.clamp_max(10.))
        got = graph.backward(idx, weights)
        torch.testing.assert_close(got, loss, atol=tol, rtol=tol)
        torch.testing.assert_close(graph.ema, ema, atol=tol, rtol=tol)
        for p, q in zip(m.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=tol, rtol=tol)
            with torch.no_grad():
                p.add_(q.grad, alpha=-1e-4)
                q.add_(q.grad, alpha=-1e-4)
    # Compare captured optimizer state as well as parameter updates.
    opts = [torch.optim.AdamW(x.parameters(), fused=True, capturable=True)
            for x in (m, ref)]
    eager = LinearMtpGraph(ref, data, 2)
    graph = LinearMtpGraph(m, data, 2)
    for i, ids in enumerate(([0, 1], [2], [2, 1], [0])):
        for opt in opts:
            opt.param_groups[0]['lr'] = .001 / (i+1)
        idx = torch.tensor(ids, device='cuda')
        weights = (.1, 1., .1)
        graph.step(idx, weights, opts[0])
        eager.backward(idx, weights)
        opts[1].step()
        for p, q in zip(m.parameters(), ref.parameters()):
            torch.testing.assert_close(p, q, atol=tol, rtol=tol)
            assert opts[0].state[p]['step'].item() == i+1
    print(dtype, virial, 'passed')


if __name__ == '__main__':
    for precision in (torch.float32, torch.float64):
        for fit_virial in (True, False):
            check(precision, fit_virial)
