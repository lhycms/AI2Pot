# SPDX-License-Identifier: LGPL-3.0-only
"""Check Lightning-compatible epoch-boundary resume with fixed sampler order."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from ai2pot.models import LitLinearMtp
from ai2pot.trainer import FastTrainer
from test_linear_mtp_tt import example


class StopAfterOne(L.Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        trainer.should_stop = True


def check(level, basis, directory):
    torch.manual_seed(37)
    labels, batch = example(torch.float32)
    batch[2].clamp_max_(58)
    data = TensorDataset(*[v.repeat(4, *([1]*(v.ndim-1))) for v in (*batch, *labels)])
    data.type_map, data.device = [3, 8], batch[0].device
    data.has_virial, data.torch_float_dtype = True, torch.float32

    def fit(name, path=None, stop=False):
        torch.manual_seed(43)
        lit = LitLinearMtp([3, 8], mtp_level=level, fit_virial=True,
                           use_tt=True, use_evo=True, evo_basis=basis, use_cuda_graph=True,
                           fused_optimizer=True, lr_start=1e-4, lr_end=1e-6,
                           max_clip_norm=.04, weight_decay=.01, zbl_rmax=0.)
        with torch.no_grad():
            lit.model.coeffs_tensor.mul_(.015)
            lit.model.q_scaler_tensor.uniform_(.75, 1.5)
        ckpt = ModelCheckpoint(dirpath=directory/name, save_top_k=0, save_last=True)
        trainer = FastTrainer.with_lightning_io(
            accelerator='gpu', devices=1, max_epochs=3, logger=False,
            callbacks=[ckpt, StopAfterOne()] if stop else [ckpt], log_every_n_steps=3,
            enable_progress_bar=False, enable_model_summary=False, limit_val_batches=0)
        trainer.fit(lit, train_dataloaders=DataLoader(data, batch_size=1), ckpt_path=path)
        return ckpt.last_model_path

    full = fit("full")
    first = fit("first", stop=True)
    resumed = fit("resumed", first)
    with patch.dict(sys.modules, {"ai2pot.trainer._evo_step": None}):
        fallback = fit("fallback", first)
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    assert load(first)["global_step"] == len(data)
    ref = load(full)
    for path in (resumed, fallback):
        got = load(path)
        assert got["epoch"] == ref["epoch"] == 2
        assert got["global_step"] == ref["global_step"] == 3*len(data)
        assert got["lr_schedulers"] == ref["lr_schedulers"]
        assert got["hyper_parameters"]["evo_basis"] == basis
        opt = got["optimizer_states"][0]
        assert not opt["param_groups"][0]["capturable"]
        assert all(v["step"].item() == 3*len(data) for v in opt["state"].values())
        for key in ("state_dict", "optimizer_states"):
            torch.testing.assert_close(ref[key], got[key], rtol=2e-4, atol=3e-6)
        err = max((v-got["state_dict"][k]).abs().max().item()
                  for k, v in ref["state_dict"].items() if v.is_floating_point() and
                  k.endswith(('coeffs_tensor', 'type_bias_tensor')))
        print('RESUME', level, Path(path).parent.name, got["global_step"], err, flush=True)


if __name__ == '__main__':
    for level, basis in ((18, 'legendre'), (20, 'paired'), (20, 'hybrid')):
        with tempfile.TemporaryDirectory() as root:
            check(level, basis, Path(root))
