# SPDX-License-Identifier: LGPL-3.0-only
"""Lightning integration for the AI2Pot CLI's single-GPU training contract.

Only replace the inner training loop. Lightning still owns setup, validation,
callbacks, loggers, scheduler construction, checkpointing and restoration.
Keep all private loop API dependencies in this module.
"""
import torch
import lightning as L
from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop

from .fast_trainer import _GRAPHS


def build_trainer(**kwargs):
    trainer = L.Trainer(**kwargs)
    trainer.fit_loop.epoch_loop = _FastEpochLoop(trainer)
    return trainer


class _FastEpochLoop(_TrainingEpochLoop):
    graph = None

    def _prepare(self, model, data, bs):
        if not (model.model.use_tt and model.use_cuda_graph and model.fused_optimizer):
            raise ValueError("FastTrainer requires TT, CUDA Graph and fused AdamW")
        if data.device != model.device or data.type_map != model.model.type_map_tensor.tolist():
            raise ValueError("Dataset and model must share a device and element ordering")
        if data.torch_float_dtype != model.dtype or data.has_virial != model.model.fit_virial:
            raise ValueError("Dataset precision and targets must match model")
        self.graph = _GRAPHS[type(model)](
            model.model, data[:], min(bs, len(data)),
            max_clip_norm=model.max_clip_norm_tensor.item(), collect_metrics=True, defer_grad_check=True)
        if model.avg_grad_norm_tensor.item() >= 0:
            self.graph.ema.copy_(model.avg_grad_norm_tensor)
        # Dedicated pinned rows keep async copies valid until the epoch barrier.
        self.staging = torch.empty((self.trainer.num_training_batches, 3),
                                   dtype=model.dtype, pin_memory=True)
        self.names = ["train/mse", "train/e_rmse", "train/f_rmse"]
        if model.model.fit_virial:
            self.names.append("train/v_rmse")
        self.names += ["grad/raw_norm", "grad/avg_norm", "grad/clip_threshold"]

    def _advance_progress(self, count):
        # Mirror Lightning's automatic optimization counters in bulk. The
        # inherited on_advance_end performs validation and counts the final step.
        opt = self.automatic_optimization.optim_progress.optimizer
        for progress in (self.batch_progress, self.scheduler_progress, opt.step, opt.zero_grad):
            for tracker in (progress.current, progress.total):
                for key in ("ready", "started", "processed", "completed"):
                    if hasattr(tracker, key):
                        setattr(tracker, key, getattr(tracker, key) + count)
        self.batch_progress.is_last_batch = True
        self._batches_that_stepped += count - 1

    def advance(self, data_fetcher):
        trainer = self.trainer
        model = trainer.lightning_module
        loader = trainer.train_dataloader
        data = loader.dataset
        bs = loader.batch_size
        opt = trainer.optimizers[0]
        scheduler = trainer.lr_scheduler_configs[0].scheduler
        if self.graph is None:
            self._prepare(model, data, bs)
        graph = self.graph
        self.val_loop.restarting = False
        # Lightning created the iterator (including its worker seed). Use
        # its sampler order while gathering actual samples on the GPU.
        order = torch.tensor(list(loader.sampler), device=model.device, dtype=torch.long)
        batches = order.split(bs)
        if len(batches) != trainer.num_training_batches or self.batch_progress.current.ready:
            raise ValueError("FastTrainer requires full epochs and epoch-boundary checkpoints")
        connector = trainer._logger_connector
        connector.on_batch_start(None)
        graph.totals.zero_()
        weights = [(getattr(model, k+"_wgt_start"), getattr(model, k+"_wgt_end"))
                   for k in ("e", "f", "v")]
        group = opt.param_groups[0]
        offset = self._batches_that_stepped
        interval = trainer.log_every_n_steps
        bar = trainer.progress_bar_callback
        # Capturable is needed for the update graph only. Save the same AdamW
        # options as Lightning, including when switching trainers on resume.
        previous = group["capturable"]
        group["capturable"] = True
        try:
            for i, idx in enumerate(batches):
                lr = group["lr"]
                f = lr / model.lr_start
                current = tuple(a*f + b*(1-f) for a, b in weights)
                row_weights = self.staging[i]
                row_weights.copy_(torch.as_tensor(current, dtype=model.dtype))
                graph.step(idx, row_weights, opt)
                scheduler.step()
                log = interval > 0 and (offset+i+1) % interval == 0
                show = bar is not None and ((i+1) % 512 == 0 or i+1 == len(batches))
                if log or show:
                    values = dict(zip(self.names, graph.last_metrics.tolist()))
                    if log:
                        row = {k+"_step": v for k, v in values.items()}
                        row.update({"train/lr": lr, "epoch": trainer.current_epoch})
                        row.update(zip(("train/e_wgt", "train/f_wgt", "train/v_wgt"), current))
                        connector.log_metrics(row, step=offset+i)
                    if show:
                        connector.progress_bar_metrics.update(
                            {k+"_step": v for k, v in values.items() if k.startswith("train/")})
                        bar.on_train_batch_end(trainer, model, {}, None, i)
        finally:
            group["capturable"] = previous
        if graph.found_inf is not None and graph.found_inf.item():
            raise RuntimeError("Non-finite TT gradient norm")
        model.avg_grad_norm_tensor.copy_(graph.ema)
        self._advance_progress(len(batches))
        data_fetcher.fetched = len(batches)
        data_fetcher.done = True
        means = graph.totals / len(data)
        if not torch.isfinite(means).all():
            raise RuntimeError("Non-finite training metric")
        for name, value in zip(self.names, means):
            self._results.log("training_step", name, value, on_step=True, on_epoch=True,
                              batch_size=len(data), prog_bar=name.startswith("train/"))
        connector.on_batch_end()
        # on_batch_end sees the reduced values. Keep the last real batch in
        # the step display when Lightning refreshes the bar at epoch end.
        if bar is not None:
            connector.progress_bar_metrics.update(
                {k+"_step": v for k, v in values.items() if k.startswith("train/")})

    def teardown(self):
        self.graph = self.staging = None
        super().teardown()
