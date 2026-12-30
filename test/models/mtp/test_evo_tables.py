# SPDX-License-Identifier: LGPL-3.0-only
"""Check the generated scalars independently of the compiled MTP evaluators."""
import importlib.util
from pathlib import Path

import torch


# Keep this test runnable on hosts without the native AI2Pot extensions.
source = Path(__file__).resolve().parents[3] / "ai2pot/models/mtp/_evo.py"
spec = importlib.util.spec_from_file_location("evo_tables", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def check(level, basis):
    count, basic, products, mapping, channels = module.evo_tables(level, basis)
    mapping = mapping.tolist()
    assert len(set(mapping)) == len(mapping)
    depth = [1]*len(basic) + [0]*(count.item()-len(basic))
    for a, b, _, dst in products.tolist():
        assert a < dst and b < dst and depth[a] and depth[b]
        assert depth[dst] in (0, depth[a]+depth[b])
        depth[dst] = depth[a]+depth[b]
    assert all(depth)
    assert max(depth[d] for d in mapping) == (10 if level == 18 else 12)
    torch.manual_seed(394)
    r = torch.randn(17, 3, dtype=torch.float64)
    unit = r/r.norm(dim=-1, keepdim=True)
    radial = torch.randn(17, channels.item(), dtype=torch.float64)*.2
    rotation = torch.tensor([[1, 2, 2], [2, 1, -2], [-2, 2, -1]], dtype=torch.float64) / 3

    def evaluate(u, w):
        x = [0.]*count.item()
        for q, (mu, a, b, c) in enumerate(basic.tolist()):
            x[q] = float((w[:, mu]*u[:, 0]**a*u[:, 1]**b*u[:, 2]**c).sum())
        for a, b, coeff, dst in products.tolist():
            x[dst] += coeff*x[a]*x[b]
        return torch.tensor([x[k] for k in mapping], dtype=torch.float64)

    ref = evaluate(unit, radial)
    transformed = evaluate((unit @ rotation).flip(0), radial.flip(0))
    err = (ref-transformed).abs().max().item()
    assert torch.allclose(ref, transformed, rtol=1e-10, atol=1e-11), err
    print(level, basis, count.item(), len(mapping), max(depth)+1, err)


def test_evo_tables():
    for level, basis in ((18, "legendre"), (20, "legendre"),
                         (20, "paired"), (20, "hybrid")):
        check(level, basis)


if __name__ == "__main__":
    test_evo_tables()
