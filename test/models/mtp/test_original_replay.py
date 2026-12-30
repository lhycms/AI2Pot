# SPDX-License-Identifier: LGPL-3.0-only
"""Differential tests against the original TT graph, not Evo descriptors."""
from copy import deepcopy
from collections import Counter
import struct
import torch
from ai2pot.models.mtp.graph_training import LinearMtpGraph
from ai2pot.models.mtp.linear_mtp import LinearMtp
from ai2pot.trainer._mtp_replay import MtpReplay, _plan, prepare_replay, batch_loss
from test_linear_mtp_tt import example


def test_product_schedule():
    for level in range(2,21,2):
        model = LinearMtp([3,8], mtp_level=level, use_tt=True)
        edges = [tuple(x) for x in model.alpha_index_times_tensor.tolist()]
        packed, stops, _ = _plan(model)
        table = packed.tolist()
        forward, reverse = [], []
        start = 0
        for layer, stop in enumerate(stops):
            owners = set()
            for group in range(start, stop):
                pos = group*96
                flags = table[pos][1]
                width = 1 << ((flags >> 11) & 7)
                extra = (flags >> 14) & 3
                offset = table[pos+32][1] & 65535
                assert width in (1,2,4,8,16,32)
                for lane in range(0,32,width):
                    dest = table[pos+lane][1] & 2047
                    if dest == 2047:
                        continue
                    assert dest not in owners
                    owners.add(dest)
                    for tile in [group, *range(offset, offset+extra)]:
                        for j in range(3):
                            for k in range(width):
                                x, y = table[tile*96+j*32+lane+k]
                                c, = struct.unpack('f',struct.pack('I', y & 0xffff0000))
                                if c:
                                    out = forward if layer < 3 else reverse
                                    out.append((x & 65535, x >> 16, c, dest))
            start = stop
        assert Counter(forward) == Counter(edges)
        assert Counter(reverse) == Counter(
            term for a,b,c,d in edges for term in [(d,b,c,a),(d,a,c,b)])
        print('PLAN',level,len(forward),len(reverse))


def check(level, bs, virial, width=65):
    torch.manual_seed(101+level)
    labels, batch = example(torch.float32)
    batch[2].clamp_max_(width)
    data = [t.repeat(5, *([1]*(t.ndim-1)))[:9] for t in (*batch, *labels)]
    model = LinearMtp([3,8], mtp_level=level, fit_virial=virial, use_tt=True,
                      rmin=1., zbl_rmax=2., zbl_typewise_factor=0.).cuda()
    with torch.no_grad():
        model.coeffs_tensor.mul_(.02)
        model.q_scaler_tensor.uniform_(.75,1.5)
    models = (model,deepcopy(model))
    opts = [torch.optim.AdamW(m.parameters(), lr=.0001, fused=True, capturable=True)
            for m in models]
    graphs = [LinearMtpGraph(m, data, min(bs,9), collect_metrics=True, defer_grad_check=True)
              for m in models]
    g = graphs[1]
    plan = prepare_replay(g, opts[1])
    assert plan is not None
    w = torch.tensor([1., 3., .1, .0001], device='cuda')
    indices = torch.randperm(9,device='cuda')
    worst = 0.
    for idx in indices.split(bs):
        ref = graphs[0]
        ref.weights.copy_(w[:3])
        loss, stats, grads = ref._loss.compute([t[idx] for t in ref.data])
        got, sums, raw = batch_loss(g, plan, idx.int(), w)
        sizes = [p.numel() for p in model.parameters()]
        rms = torch.sqrt(sums[:3]/torch.stack([sums.new_tensor(len(idx)),3*sums[3],sums.new_tensor(9*len(idx))]))
        n = 3 if virial else 2
        for x,y in zip((got,rms[:n],*raw.mean(0).split(sizes)),(loss,stats[:n],*grads)):
            worst = max(worst, (x-y).abs().max().item())
            torch.testing.assert_close(x,y,rtol=2e-4,atol=2e-5)
    for graph, opt in zip(graphs, opts):
        graph.step(indices[:bs],w[:3],opt)
    fast = MtpReplay(g,opts[1],plan)
    for _ in range(2):
        for idx in indices.split(bs*fast.capacity):
            for ids in idx.split(bs):
                graphs[0].step(ids,w[:3],opts[0])
            fast.run(w.repeat((len(idx)+bs-1)//bs,1),idx)
    for x,y in zip(*[m.parameters() for m in models]):
        torch.testing.assert_close(x,y,rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(opts[0].state[x],opts[1].state[y],rtol=2e-4,atol=2e-5)
    torch.testing.assert_close(graphs[0].totals,g.totals,rtol=2e-4,atol=2e-5)
    print('PASS',level,bs,virial,width,plan[2],worst)
    before = [p.detach().clone() for p in models[1].parameters()]
    bad = w.clone()
    bad[0]=float('nan')
    fast.run(bad[None],indices[:bs])
    assert g.found_inf.item()
    assert all(torch.equal(x,y) for x,y in zip(before,models[1].parameters()))


def test_original_replay():
    for level in range(2,21,2):
        for virial in [False,True]:
            check(level,3,virial)
    for level in [18,20]:
        for bs in (1,2,4,5,8,16):
            check(level,bs,True,58)


def test_original_resume():
    import os
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from lightning.pytorch.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset
    from ai2pot.models import LitLinearMtp
    from ai2pot.trainer import FastTrainer
    from test_evo_resume import StopAfterOne

    torch.manual_seed(37)
    labels, batch = example(torch.float32)
    data = TensorDataset(*[v.repeat(5, *([1]*(v.ndim-1))) for v in (*batch, *labels)])
    data.type_map, data.device = [3, 8], batch[0].device
    data.has_virial, data.torch_float_dtype = True, torch.float32

    def fit(name, path=None, stop=False, enabled=True):
        torch.manual_seed(43)
        lit = LitLinearMtp([3, 8], mtp_level=level, fit_virial=True,
                           use_tt=True, use_evo=False, use_cuda_graph=True,
                           fused_optimizer=True, lr_start=1e-4, lr_end=1e-6,
                           max_clip_norm=.04, weight_decay=.01, zbl_rmax=0.)
        with torch.no_grad():
            lit.model.coeffs_tensor.mul_(.015)
            lit.model.q_scaler_tensor.uniform_(.75, 1.5)
        ckpt = ModelCheckpoint(dirpath=Path(root)/name, save_top_k=0, save_last=True)
        trainer = FastTrainer.with_lightning_io(
            accelerator='gpu', devices=1, max_epochs=3, logger=False,
            callbacks=[ckpt, StopAfterOne()] if stop else [ckpt], log_every_n_steps=3,
            enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0)
        with patch.dict(os.environ, {'AI2POT_MTP_REPLAY': str(int(enabled))}):
            trainer.fit(lit, train_dataloaders=loader, ckpt_path=path)
        return ckpt.last_model_path

    def load(path):
        return torch.load(path, map_location='cpu', weights_only=False)

    for level, bs in [(18,1), (20,3), (12,16)]:
        loader = DataLoader(data, batch_size=bs)
        with tempfile.TemporaryDirectory() as root:
            ref = load(fit("full"))
            first = fit("first", stop=True)
            assert load(first)["global_step"] == len(loader)
            for key, enabled in [("resume",True), ("tt",False)]:
                got = load(fit(key, first, enabled=enabled))
                assert got["epoch"] == ref["epoch"] == 2
                assert got["global_step"] == ref["global_step"] == 3*len(loader)
                assert got["lr_schedulers"] == ref["lr_schedulers"]
                opt = got["optimizer_states"][0]
                assert not opt["param_groups"][0]["capturable"]
                assert all(v["step"].item() == 3*len(loader) for v in opt["state"].values())
                torch.testing.assert_close(ref["state_dict"], got["state_dict"],
                                           rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(ref["optimizer_states"], got["optimizer_states"],
                                           rtol=2e-4, atol=2e-5)
                print('RESUME', level, bs, key, got["global_step"], flush=True)


if __name__=='__main__':
    test_product_schedule()
    test_original_replay()
    test_original_resume()
