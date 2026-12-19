# SPDX-License-Identifier: LGPL-3.0-only
"""Run on a single CUDA device with the TT libraries installed."""
import tempfile
from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset

from ai2pot.models import LitLinearMtp, LitNep, LitNNMtp, LitNnmtp, LitPotentialBase


def batches(virial):
    # Unequal structures with local atoms and a one-frame tail.
    counts = torch.tensor([3, 2, 3, 2, 3], dtype=torch.int32)
    ilist = torch.arange(3, dtype=torch.int32).repeat(5, 1)
    degree = torch.tensor([[2, 2, 2], [1, 1, 0]], dtype=torch.int32).repeat(3, 1)[:5]
    first = torch.tensor([[1, 2], [0, 2], [0, 1]], dtype=torch.int32).repeat(5, 1, 1)
    pos = torch.tensor([[0., 0., 0.], [1.8, .3, .4], [.5, 2., .2]])
    coords = (pos[first.long()] - pos[None, :, None, :]) * torch.linspace(.9, 1.1, 5)[:, None, None, None]
    types = torch.tensor([[0, 1, 0]], dtype=torch.int32).repeat(5, 1)
    data = [counts, ilist, degree, first, coords, types, torch.zeros_like(counts),
            torch.randn(5), torch.randn(5, 3, 3)]
    if virial:
        data.append(torch.randn(5, 9))
    return DataLoader(TensorDataset(*data), batch_size=2)


def fit(cls, virial, tt, graph, fused, directory):
    torch.manual_seed(42)
    lit = cls([3, 8], fit_virial=virial, use_tt=tt, use_cuda_graph=graph,
              fused_optimizer=fused, max_clip_norm=.4)
    with torch.no_grad():
        lit.model.coeffs_tensor.mul_(.05)
        lit.model.q_scaler_tensor.uniform_(.75, 1.5)
    data = batches(virial)
    trainer = L.Trainer(accelerator='gpu', devices=1, max_epochs=2, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, num_sanity_val_steps=0,
                        accumulate_grad_batches=2, default_root_dir=directory)
    trainer.fit(lit, train_dataloaders=data, val_dataloaders=data)
    assert trainer.global_step == 4
    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 4
    opt = trainer.optimizers[0]
    assert bool(opt.param_groups[0]['fused']) == fused
    assert all(opt.state[p]['step'].item() == 4 for p in lit.model.parameters())
    assert lit._batch_replay is None
    assert lit.avg_grad_norm_tensor.item() > 0
    metrics = trainer.callback_metrics
    assert all(torch.isfinite(t).all() for t in metrics.values())
    if graph and fused:
        path = Path(directory) / 'model.ckpt'
        trainer.save_checkpoint(path)
        restored = cls.load_from_checkpoint(path, map_location='cpu')
        assert restored.use_tt and restored.use_cuda_graph and restored.fused_optimizer
        assert restored._batch_replay is None
        for k, v in lit.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[k], v)
        if virial:
            resumed = L.Trainer(accelerator='gpu', devices=1, max_epochs=3, logger=False,
                                enable_checkpointing=False, enable_progress_bar=False,
                                enable_model_summary=False, accumulate_grad_batches=2,
                                default_root_dir=directory, limit_val_batches=0)
            resumed.fit(restored, train_dataloaders=data, ckpt_path=path)
            assert resumed.global_step == 6
            assert resumed.lr_scheduler_configs[0].scheduler.last_epoch == 6
            assert all(state['step'].item() == 6 for state in resumed.optimizers[0].state.values())
    print(cls.__name__, virial, tt, graph, fused, float(metrics['train/mse_epoch']), flush=True)
    return {k: v.detach().cpu() for k, v in lit.state_dict().items()}, {
        k: v.detach().cpu() for k, v in metrics.items()}


def test_options():
    assert LitNnmtp is LitNNMtp
    for cls in (LitPotentialBase, LitLinearMtp, LitNep, LitNNMtp):
        lit = cls([3, 8])
        assert not (lit.use_tt or lit.use_cuda_graph or lit.fused_optimizer)
        try:
            cls([3, 8], use_cuda_graph=True)
        except ValueError as e:
            assert 'use_tt' in str(e)
        else:
            raise AssertionError('graph without TT')
    with tempfile.TemporaryDirectory() as directory:
        for cls in (LitLinearMtp, LitNep, LitNNMtp):
            for virial in (False, True):
                for fused in (False, True):
                    fit(cls, virial, False, False, fused, directory)
                    eager = fit(cls, virial, True, False, fused, directory)
                    replay = fit(cls, virial, True, True, fused, directory)
                    for a, b in zip(eager, replay):
                        assert a.keys() == b.keys()
                        for key in a:
                            torch.testing.assert_close(a[key], b[key], atol=1e-4, rtol=1e-4,
                                                       msg=lambda msg: f'{key}: {msg}')


if __name__ == '__main__':
    test_options()
