# SPDX-License-Identifier: LGPL-3.0-only
"""Single-device, GPU-resident training with no Lightning fit loop."""
import csv
import math
import time
from pathlib import Path

import lightning as L
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm.auto import trange

from ai2pot.data import ExtxyzUsettDataModule
from ai2pot.models import LitLinearMtp, LitNep, LitNNMtp
from ai2pot.models.mtp.graph_training import LinearMtpGraph, NNMtpGraph
from ai2pot.models.nep.graph_training import NepGraph
from ai2pot.models.potential_train_utils import DescriptorNormCallbackBase, EnergyShiftCallback


_GRAPHS = {LitLinearMtp: LinearMtpGraph, LitNep: NepGraph, LitNNMtp: NNMtpGraph}


def _optimizer(model, steps, epochs):
    # Match LitPotentialBase.configure_optimizers, including one warmup epoch.
    opt = torch.optim.AdamW(model.model.parameters(), lr=model.lr_start,
                            weight_decay=model.weight_decay, fused=True, capturable=True)
    warm = LinearLR(opt, start_factor=1e-4, total_iters=steps)
    cosine = CosineAnnealingLR(opt, T_max=max(1, steps*(epochs-1)), eta_min=model.lr_end)
    return opt, SequentialLR(opt, [warm, cosine], milestones=[steps])


def _restore(path, model, opt, scheduler, rng, steps, epochs, restart):
    state = torch.load(path, map_location="cpu", weights_only=True)
    start = state["epoch"] + 1
    if state["global_step"] != start * steps or start >= epochs:
        raise ValueError("Resume requires a completed epoch, same steps per epoch and more epochs")
    # The type map is a buffer. Loading a differently ordered checkpoint
    # would silently reinterpret all cached atom types.
    saved_hp = state["hyper_parameters"]
    for key, value in model.hparams.items():
        if key not in ("use_tt", "use_cuda_graph", "fused_optimizer") and saved_hp.get(key, value) != value:
            raise ValueError(f"Resume requires matching model setting: {key}")
    model.load_state_dict(state["state_dict"])
    opt.load_state_dict(state["optimizer_states"][0])
    group = opt.param_groups[0]
    group.update(fused=True, capturable=True)
    for params in opt.state.values():
        params["step"] = params["step"].to(model.device)
    if "fast_rng" in state:
        if state["shuffle_device"] != rng.device.type:
            raise ValueError("Resume requires the same shuffle mode")
        rng.set_state(state["fast_rng"])
    saved = state["lr_schedulers"][0]
    if restart is not None or "_schedulers" not in saved:
        if restart is not None and group["lr"] <= model.lr_end * 1.1:
            group["lr"] = restart
        group["initial_lr"] = group["lr"]
        scheduler = CosineAnnealingLR(opt, T_max=(epochs-start)*steps, eta_min=model.lr_end)
    if restart is None:
        scheduler.load_state_dict(saved)
    return start, scheduler


class FastTrainer:
    """Use a dedicated trainer per fit. Checkpoints are written at epoch boundaries."""

    @classmethod
    def with_lightning_io(cls, **kwargs):
        """Keep Lightning's CLI callbacks, validation and checkpoint format."""
        from .lightning_io import build_trainer
        return build_trainer(**kwargs)

    def __init__(self, *, max_epochs, log_dir, seed=42, device=0,
                 enable_descriptor_norm=True, enable_energy_shift=False,
                 enable_progress_bar=False, lightning_shuffle=False):
        if type(max_epochs) is not int or max_epochs < 1:
            raise ValueError("max_epochs must be positive")
        self.max_epochs = max_epochs
        self.log_dir = Path(log_dir)
        self.seed = seed
        self.device = torch.device("cuda", device)
        self.normalize = enable_descriptor_norm
        self.shift = enable_energy_shift
        self.progress = enable_progress_bar
        self.lightning_shuffle = lightning_shuffle

    def fit(self, model, datamodule, ckpt_path=None, lr_restart=None):
        if type(model) not in _GRAPHS or not (
                model.model.use_tt and model.use_cuda_graph and model.fused_optimizer):
            raise ValueError("FastTrainer requires MTP, NEP or NNMTP with TT, CUDA Graph and fused AdamW")
        if not isinstance(datamodule, ExtxyzUsettDataModule):
            raise ValueError("FastTrainer requires Dataset.train_speedup.use_tt=true")
        if lr_restart is not None and (not ckpt_path or not math.isfinite(lr_restart) or lr_restart <= 0):
            raise ValueError("lr_restart must be positive and requires resume_ckpt")
        with torch.cuda.device(self.device):
            self.datamodule = datamodule
            datamodule.setup("fit")
            data = datamodule.trainset_dataset
            if data.device != self.device or data.type_map != model.model.type_map_tensor.tolist():
                raise ValueError("Dataset device or type map differs from model")
            if data.has_virial != model.model.fit_virial or data.torch_float_dtype != model.dtype:
                raise ValueError("Dataset targets and precision must match model")
            model.to(self.device).train()
            if not ckpt_path:
                if self.normalize:
                    DescriptorNormCallbackBase().on_fit_start(self, model)
                if self.shift:
                    EnergyShiftCallback().on_fit_start(self, model)
            return self._train(model, data, datamodule.batch_size, ckpt_path, lr_restart)

    def _train(self, model, data, batch_size, path, restart):
        n = len(data)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        steps = math.ceil(n / batch_size)
        opt, scheduler = _optimizer(model, steps, self.max_epochs)
        rng = torch.Generator(device="cpu" if self.lightning_shuffle else self.device)
        rng.manual_seed(self.seed)
        if self.lightning_shuffle:
            rng.set_state(torch.get_rng_state())
        start = 0
        if path:
            start, scheduler = _restore(path, model, opt, scheduler, rng, steps,
                                        self.max_epochs, restart)
        graph = _GRAPHS[type(model)](model.model, data[:], min(batch_size, n),
                                    max_clip_norm=model.max_clip_norm_tensor.item(),
                                    collect_metrics=True)
        if model.avg_grad_norm_tensor.item() >= 0:
            graph.ema.copy_(model.avg_grad_norm_tensor)
        weights = [(getattr(model, k+"_wgt_start"), getattr(model, k+"_wgt_end"))
                   for k in ("e", "f", "v")]
        folder = self.log_dir / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        last = folder / "last.ckpt"
        names = ["train/mse_epoch", "train/e_rmse_epoch", "train/f_rmse_epoch"]
        if model.model.fit_virial:
            names.append("train/v_rmse_epoch")
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with (self.log_dir / "metrics.csv").open("x", newline="") as file:
            log = csv.writer(file)
            log.writerow(["epoch", "step", "train/lr", *names,
                          "train/e_wgt", "train/f_wgt", "train/v_wgt", "seconds"])
            for epoch in trange(start, self.max_epochs, disable=not self.progress):
                if self.lightning_shuffle:
                    # DataLoader consumes a worker base seed, then RandomSampler's seed.
                    torch.empty((), dtype=torch.int64).random_(generator=rng)
                    seed = torch.empty((), dtype=torch.int64).random_(generator=rng).item()
                    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(self.device)
                else:
                    order = torch.randperm(n, device=self.device, generator=rng)
                graph.totals.zero_()
                for idx in order.split(batch_size):
                    lr = opt.param_groups[0]["lr"]
                    f = lr / model.lr_start
                    current = tuple(a*f + b*(1-f) for a, b in weights)
                    graph.step(idx, current, opt)
                    scheduler.step()
                metrics = (graph.metrics / n).tolist()
                if not all(map(math.isfinite, metrics)):
                    raise RuntimeError("Non-finite training metric")
                model.avg_grad_norm_tensor.copy_(graph.ema)
                step = steps*(epoch+1)
                log.writerow([epoch, step-1, lr, *metrics, *current, time.perf_counter()-begin])
                file.flush()
                checkpoint = dict(state_dict=model.state_dict(), hyper_parameters=dict(model.hparams),
                                  epoch=epoch, global_step=step, optimizer_states=[opt.state_dict()],
                                  lr_schedulers=[scheduler.state_dict()], fast_rng=rng.get_state(),
                                  shuffle_device=rng.device.type, **{"pytorch-lightning_version": L.__version__})
                tmp = last.with_suffix(".tmp")
                torch.save(checkpoint, tmp)
                tmp.replace(last)
        print(f"FastTrainer steps={step} seconds={time.perf_counter()-begin:.4f} "
              f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.3f} checkpoint={last}")
        return last
