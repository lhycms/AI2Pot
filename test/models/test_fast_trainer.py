# SPDX-License-Identifier: LGPL-3.0-only
"""Compare full optimizer trajectories on one GPU. Run as a script."""
import csv
import tempfile
from unittest.mock import patch
from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader, TensorDataset

from ai2pot.data import ExtxyzUsettDataModule
from ai2pot.models import LitLinearMtp, LitNep, LitNNMtp
from ai2pot.trainer import FastTrainer
from test_lightning_options import batches


class Cached(ExtxyzUsettDataModule):
    def setup(self, stage=None):
        pass


def compare(cls, virial, root):
    torch.manual_seed(7)
    data = TensorDataset(*(x.cuda() for x in batches(virial).dataset.tensors))
    data.type_map = [3, 8]
    data.device = data.tensors[0].device
    data.has_virial = virial
    data.torch_float_dtype = torch.float32
    dm = Cached(batch_size=2)
    dm.trainset_dataset = data

    def initialize():
        torch.manual_seed(42)
        lit = cls([3, 8], fit_virial=virial, use_tt=True, use_cuda_graph=True,
                  fused_optimizer=True, max_clip_norm=.04, weight_decay=.01)
        with torch.no_grad():
            lit.model.coeffs_tensor.mul_(.05)
            lit.model.q_scaler_tensor.uniform_(.75, 1.5)
        return lit

    if virial:
        # Interrupt a run without changing the scheduler horizon, then resume.
        def run(folder, path=None):
            trainer = FastTrainer(max_epochs=3, log_dir=root/folder, enable_descriptor_norm=False)
            return trainer.fit(initialize(), dm, ckpt_path=path)

        complete = run("complete")
        with patch("ai2pot.trainer.fast_trainer.trange", return_value=range(1)):
            partial = run("partial")
        continued = run("continued", partial)
        a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in (complete, continued)]
        assert torch.equal(a["fast_rng"], b["fast_rng"])
        assert a["lr_schedulers"] == b["lr_schedulers"]
        for key in ("state_dict", "optimizer_states"):
            torch.testing.assert_close(a[key], b[key], rtol=2e-5, atol=2e-6)
        print("RESUME", cls.__name__, flush=True)

    ref = initialize()
    trainer = L.Trainer(accelerator="gpu", devices=1, max_epochs=2, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, limit_val_batches=0)
    trainer.fit(ref, train_dataloaders=DataLoader(data, batch_size=2, shuffle=True))
    fast = initialize()
    options = dict(enable_descriptor_norm=False, lightning_shuffle=True)
    path = FastTrainer(max_epochs=2, log_dir=root, **options).fit(fast, dm)
    restored = cls.load_from_checkpoint(path, map_location="cpu")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    assert checkpoint["global_step"] == trainer.global_step == 6
    assert checkpoint["lr_schedulers"][0] == trainer.lr_scheduler_configs[0].scheduler.state_dict()
    with (root / "metrics.csv").open() as f:
        last = list(csv.DictReader(f))[-1]
    for key in last:
        if key.endswith("_epoch"):
            torch.testing.assert_close(float(last[key]), float(trainer.callback_metrics[key]),
                                       rtol=2e-5, atol=1e-6)
    errors = []
    for k, v in ref.state_dict().items():
        other = restored.state_dict()[k]
        torch.testing.assert_close(other, v.cpu(), rtol=2e-5, atol=2e-6)
        if v.is_floating_point():
            errors.append((other-v.cpu()).abs().max().item())
    print("MATCH", cls.__name__, virial, max(errors), flush=True)
    path = FastTrainer(max_epochs=3, log_dir=root/"resume", **options).fit(
        initialize(), dm, ckpt_path=path, lr_restart=1e-4 if virial else None)
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["global_step"] == 9
    assert all(s["step"].item() == 9 for s in state["optimizer_states"][0]["state"].values())


def test_fast_trainer():
    for cls in (LitLinearMtp, LitNep, LitNNMtp):
        for virial in (True, False):
            with tempfile.TemporaryDirectory() as folder:
                compare(cls, virial, Path(folder))


def test_invalid_gradient():
    """A deferred error must prevent both the bad and all later updates."""
    from ai2pot.models.mtp.graph_training import LinearMtpGraph
    torch.manual_seed(42)
    data = [t.cuda() for t in batches(True).dataset.tensors]
    lit = LitLinearMtp([3, 8], fit_virial=True, use_tt=True).cuda()
    with torch.no_grad():
        lit.model.coeffs_tensor.mul_(.05)
        lit.model.q_scaler_tensor.fill_(1.)
    graph = LinearMtpGraph(lit.model, data, 2, collect_metrics=True, defer_grad_check=True)
    opt = torch.optim.AdamW(lit.model.parameters(), fused=True, capturable=True)
    batch = torch.arange(2, device="cuda")
    graph.step(batch, (1., 1., 1.), opt)
    graph.step(batch, (1., 1., 1.), opt)
    before = [p.detach().clone() for p in lit.parameters()]
    graph.step(batch[:1], (float("nan"), 1., 1.), opt)
    graph.step(batch, (1., 1., 1.), opt)
    assert graph.found_inf.item() == 1
    for p, ref in zip(lit.parameters(), before):
        assert torch.equal(p, ref) and opt.state[p]["step"].item() == 2
    print("PASS nonfinite skip")


if __name__ == "__main__":
    test_fast_trainer()
    test_invalid_gradient()
