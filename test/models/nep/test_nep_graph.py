# SPDX-License-Identifier: LGPL-3.0-only
"""Verify dynamic weights, EMA clipping, tail batches and captured AdamW."""
import copy

import torch

from ai2pot.models.nep.graph_training import NepGraph
from ai2pot.models.nep.nep import Nep
from test_nep_tt import example


def check(dtype, virial):
    torch.manual_seed(283)
    labels, features = example(dtype)
    data = [torch.cat((x, x[:1])) for x in (*features, *labels)]
    model = Nep([3, 8], rmax_radial=5., rmax_angular=4., zbl_rmax=2.,
                fit_virial=virial, use_tt=True).to('cuda', dtype)
    with torch.no_grad():
        model.q_scaler_tensor.uniform_(.75, 1.5)
    ref = copy.deepcopy(model)
    graph = NepGraph(model, data, 2)
    opt, baseline = [torch.optim.AdamW(m.parameters(), fused=True, capturable=True)
                     for m in (model, ref)]
    ema = None
    tol = 1e-4 if dtype == torch.float32 else 2e-10
    for i, ids in enumerate(([1, 0], [2], [0, 2], [1])):
        idx = torch.tensor(ids, device='cuda')
        weights = (.5 + i, 2. / (1 + i), .3)
        opt.param_groups[0]['lr'] = baseline.param_groups[0]['lr'] = .001 / (i+1)
        batch = [x.index_select(0, idx) for x in data]
        baseline.zero_grad(set_to_none=True)
        count = 3 if virial else 2
        loss = ref(*weights[:count], *batch[7:7+count], *batch[:7])[0]
        loss.mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1e10, error_if_nonfinite=True)
        ema = norm if ema is None else .9*ema + .1*norm
        torch.nn.utils.clip_grad_norm_(ref.parameters(), ema.clamp_max(10.))
        baseline.step()
        got = graph.step(idx, weights, opt)
        torch.testing.assert_close(got, loss, atol=tol, rtol=tol)
        torch.testing.assert_close(graph.ema, ema, atol=tol, rtol=tol)
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=tol, rtol=tol)
            torch.testing.assert_close(p, q, atol=tol, rtol=tol)
    print(dtype, virial, 'passed')


if __name__ == '__main__':
    for precision in (torch.float32, torch.float64):
        for fit in (True, False):
            check(precision, fit)
