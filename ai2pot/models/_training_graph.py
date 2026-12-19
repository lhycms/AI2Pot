# SPDX-License-Identifier: LGPL-3.0-only
"""CUDA graph replay for fixed-shape, GPU-resident TT training."""
import torch


class _GraphLoss:
    cache_sites = False

    def __init__(self, model):
        self.model = model
        self._schedule = None
        self.params, self.scale = self._parameters(model)
        p = self.params[0]
        if not p.is_cuda or not model.use_tt or self.ops is None:
            raise ValueError(f"{type(self).__name__} requires CUDA, the TT library and use_tt=True")
        if not all(x.requires_grad for x in self.params):
            raise ValueError("Graph training requires all parameters to be trainable")
        if model.conv_energy_tensor.item() != 1 or model.conv_length_tensor.item() != 1:
            raise ValueError("Graph training requires native units")
        if model.zbl_rmax > 0 and model.zbl_typewise_factor != 0:
            if ((model.type_map_tensor < 1) | (model.type_map_tensor > 94)).any().item():
                raise ValueError("Typewise ZBL requires atomic numbers in [1, 94]")
        self.weights = p.new_zeros(3)

    def compute(self, batch):
        """Return per-frame losses, RMSEs and unclipped mean gradients."""
        m = self.model
        inputs, config = self._inputs(batch)
        zbl = (m.zbl_rmax, m.zbl_typewise_factor, m.zbl_cks_tensor, m.zbl_dks_tensor)
        targets = [*batch[6:], self.weights]
        if self.cache_sites:
            if self._schedule is None:
                self._schedule = self.ops.graph_schedule(inputs, *config)
            loss, stats, *grads = self.ops.graph_loss(inputs, *config, *zbl, targets, self._schedule)
        else:
            loss, stats, *state = self.ops.loss_forward_device_weights(
                inputs, *config, *zbl, 0., 0., 0., targets)
            grads = self.ops.loss_backward(inputs, *config, *state, torch.full_like(loss, 1 / len(batch[0])))
        return loss, stats, grads


class _TrainingGraph:
    """Gather a minibatch, differentiate its mean TT loss and clip gradients.

    Supply the full CUDA dataset in ExtxyzDataset order, with optional
    virials last. Use one instance per training run. Keep the model, dataset
    and their storage fixed and use a single stream. Call optimizer.step()
    after backward(). Each call replaces the previous parameter gradients.
    The optimizer and LR scheduler remain under caller control.
    """

    @property
    def trim_neighbors(self):
        return self.cache_sites

    def __init__(self, model, dataset, batch_size, *, capture_stream=None, max_clip_norm=10.,
                 collect_metrics=False, defer_grad_check=False):
        self._loss = self.loss_type(model)
        self.params = self._loss.params
        self.weights = self._loss.weights
        self.cache_sites = self._loss.cache_sites
        p = self.params[0]
        n = len(dataset[0])
        if not 1 <= batch_size <= n or len(dataset) < 9 + int(model.fit_virial):
            raise ValueError("Invalid batch size or missing targets")
        if any(x.device != p.device or len(x) != n for x in dataset):
            raise ValueError("Dataset must share frame count and CUDA device")
        if dataset[6].any().item():
            raise ValueError("Graph training requires local atoms only")
        self.data = (*dataset[:6], *dataset[7:9 + int(model.fit_virial)])
        if self.trim_neighbors:
            # Eliminate unused padding once, before gathering minibatches.
            width = max(1, int(dataset[2].max().item()))
            if width > dataset[4].size(2) or dataset[3].shape != dataset[4].shape[:-1]:
                raise ValueError("Invalid neighbour table width")
            self.data = (*self.data[:3], *(x[:, :, :width].contiguous() for x in self.data[3:5]),
                         *self.data[5:])
        self.model = model
        # Keep captured allocations alive even if the caller moves the module.
        self._storage = tuple(x.detach() for x in (*self.params, *model.buffers(), *self.data))
        self.ema = p.new_full((), float('nan'))
        self.max_clip_norm = float(max_clip_norm)
        # Fused AdamW consumes a device-side overflow flag. Keep it sticky
        # until the caller checks it, so a bad batch blocks subsequent updates.
        self.found_inf = p.new_zeros(()) if defer_grad_check and p.dtype == torch.float32 else None
        self.metrics = None
        if collect_metrics:
            self.totals = p.new_zeros(6 + int(model.fit_virial))
            self.last_metrics = torch.empty_like(self.totals)
            self.metrics = self.totals[:-3]
        self.graphs = {}
        self._update = None
        self._initialized = False
        # All shapes must feed the same gradient addresses to captured AdamW.
        self._shared_grads = [torch.empty_like(p) for p in self.params] if n % batch_size else None
        self.optimizer = None
        with torch.cuda.device(p.device):
            # Reuse a side stream across runs to share the cuBLAS workspace.
            stream = capture_stream if capture_stream is not None else torch.cuda.Stream()
            if stream.device != p.device or stream == torch.cuda.default_stream():
                raise ValueError("Capture requires a non-default stream on the model device")
            self._stream = stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                # Initialize the stream's BLAS workspace and static schedule once.
                self._run(torch.zeros(1, device=p.device, dtype=torch.long))
                for size in sorted({batch_size, n % batch_size} - {0}):
                    index = torch.empty(size, device=p.device, dtype=torch.long)
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    try:
                        outputs = self._run(index)
                    finally:
                        graph.capture_end()
                    self.graphs[size] = graph, index, outputs
                self.ema.fill_(float('nan'))
                if self.found_inf is not None:
                    self.found_inf.zero_()
            torch.cuda.current_stream().wait_stream(stream)

    @torch.no_grad()
    def _loss_grad(self, index):
        # Parallelize across frames as well as neighbours for wide rows.
        if self.trim_neighbors and len(index) > 1:
            batch = []
            for x in self.data:
                rows = x.reshape(len(x), -1)
                take = index[:, None].expand(-1, rows.size(1))
                batch.append(rows.gather(0, take).view(len(index), *x.shape[1:]))
        else:
            batch = [x.index_select(0, index) for x in self.data]
        return self._loss.compute(batch)

    @torch.no_grad()
    def _run(self, index):
        loss, stats, grads = self._loss_grad(index)
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        torch._foreach_mul_(grads, (1e10 / (norm + 1e-6)).clamp_max(1.))
        self.ema.copy_(torch.where(self.ema.isnan(), norm, .9*self.ema + .1*norm))
        clipped_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        threshold = self.ema.clamp_max(self.max_clip_norm)
        torch._foreach_mul_(grads, (threshold / (clipped_norm + 1e-6)).clamp_max(1.))
        if self.metrics is not None:
            # One fixed buffer across full/tail captures. Transfer only when logging.
            torch.cat((loss.mean().view(1), stats.flatten()[:len(self.metrics)-1],
                       norm.view(1), self.ema.view(1), threshold.view(1)), out=self.last_metrics)
            self.totals.add_(self.last_metrics, alpha=len(index))
        if self._shared_grads is not None:
            torch._foreach_copy_(self._shared_grads, grads)
            grads = self._shared_grads
        finite = norm.isfinite()
        if self.found_inf is not None:
            self.found_inf.masked_fill_(~finite, 1.)
        return loss, finite, grads

    def backward(self, indices, weights):
        """Use CUDA int64 frame indices and three E/F/V weights. Return detached losses."""
        return self._backward(indices, weights)

    def _backward(self, indices, weights, update_group=None):
        if (indices.ndim != 1 or indices.dtype != torch.long or indices.device != self.weights.device
                or len(indices) not in self.graphs):
            raise ValueError("Expected CUDA int64 indices of full or tail batch size")
        if any(p.data_ptr() != saved.data_ptr() for p, saved in zip(self.params, self._storage)):
            raise RuntimeError("Recreate the training graph after moving parameters")
        graph, index, (loss, finite, grads) = self.graphs[len(indices)]
        index.copy_(indices)
        values = torch.as_tensor(weights, dtype=self.weights.dtype)
        if values.shape != (3,):
            raise ValueError("Expected three E/F/V weights")
        self.weights.copy_(values, non_blocking=True)
        graph.replay()
        result = loss.clone()
        for p, grad in zip(self.params, grads):
            p.grad = grad
        if update_group is not None:
            # Overlap host capture with backward on the second batch. Capture
            # only records work. Replay still requires a finite gradient norm.
            self.lr.fill_(update_group['lr'])
            if self._update is None:
                self._capture_update(update_group)
        if (self.found_inf is None or update_group is None) and not finite.item():
            raise RuntimeError("Non-finite TT gradient norm")
        return result

    def step(self, indices, weights, optimizer):
        """Replay backward and a single-group fused AdamW update.

        Only the float learning rate may change. Use a dedicated capturable
        optimizer without hooks. The first update initializes its state.
        Capture updates separately so invalid gradients never reach AdamW.
        """
        if self.optimizer is None:
            if (type(optimizer) is not torch.optim.AdamW or len(optimizer.param_groups) != 1
                    or not optimizer.param_groups[0]['fused']
                    or not optimizer.param_groups[0]['capturable']
                    or set(optimizer.param_groups[0]['params']) != set(self.params)):
                raise ValueError("Expected a single fused capturable AdamW group for this model")
            self.optimizer = optimizer
            self.lr = self.weights.new_zeros(())
        elif optimizer is not self.optimizer:
            raise ValueError("Cannot replace a captured optimizer")
        group = optimizer.param_groups[0]
        rate = group['lr']
        if not isinstance(rate, (float, int)):
            raise ValueError("Expected a scalar Python learning rate")
        # The fused tensor-LR kernel requires FP32 rates even for doubles.
        # Keep the original Python scalar on the FP64 path.
        if not self._initialized or self.weights.dtype == torch.float64:
            loss = self.backward(indices, weights)
            optimizer.step()
            self._initialized = True
        else:
            loss = self._backward(indices, weights, group)
            self._update.replay()
        return loss

    def _capture_update(self, group):
        rate = group['lr']
        with torch.cuda.device(self.weights.device):
            stream = self._stream
            stream.wait_stream(torch.cuda.current_stream())
            try:
                group['lr'] = self.lr
                if self.found_inf is not None:
                    self.optimizer.found_inf = self.found_inf
                with torch.cuda.stream(stream):
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    try:
                        self.optimizer.step()
                    finally:
                        graph.capture_end()
                    self._update = graph
            finally:
                torch.cuda.current_stream().wait_stream(stream)
                group['lr'] = rate
                if self.found_inf is not None:
                    del self.optimizer.found_inf


class _MeanLoss(torch.autograd.Function):
    """Expose the replayed mean gradient to Lightning's automatic backward."""

    @staticmethod
    def forward(ctx, loss, grads, *params):
        ctx.save_for_backward(*grads)
        return loss.mean()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        # Lightning can scale the loss, e.g. for gradient accumulation.
        return None, None, *(upstream * grad for grad in ctx.saved_tensors)


class _BatchReplay:
    """Capture just the TT computation on batches supplied by Lightning."""

    def __init__(self, loss):
        self.loss = loss
        self.stream = torch.cuda.Stream(device=loss.weights.device)
        self.graphs = {}
        self.storage = tuple(x.detach() for x in self._tensors())

    def _tensors(self):
        return (*self.loss.model.parameters(), *self.loss.model.buffers())

    @torch.no_grad()
    def _capture(self, batch):
        static = tuple(x.clone(memory_format=torch.contiguous_format) for x in batch)
        graph = torch.cuda.CUDAGraph()
        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Build the product schedule and initialize stream-local workspaces.
            self.loss.compute(static)
            graph.capture_begin()
            try:
                outputs = self.loss.compute(static)
            finally:
                graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)
        return graph, static, outputs

    def __call__(self, data, weights):
        device = self.loss.weights.device
        if any(t.device != device for t in data):
            raise ValueError("CUDA graph batches must be on the model device")
        if any(x.data_ptr() != ref.data_ptr() for x, ref in zip(self._tensors(), self.storage)):
            raise RuntimeError("Model storage changed during graph training. Restart fit.")
        if data[6].any().item():
            raise ValueError("Graph training requires local atoms only")
        batch = (*data[:6], *data[7:])
        key = tuple((x.shape, x.dtype) for x in batch)
        with torch.cuda.device(device):
            self.loss.weights.copy_(torch.as_tensor(weights, dtype=self.loss.weights.dtype),
                                    non_blocking=True)
            if key not in self.graphs:
                # Keep full and partial batches without unbounded graph pools.
                if len(self.graphs) == 2:
                    self.graphs.pop(next(iter(self.graphs)))
                self.graphs[key] = self._capture(batch)
            graph, static, (loss, stats, grads) = self.graphs[key]
            for dst, src in zip(static, batch):
                dst.copy_(src.detach())
            graph.replay()
            # Outputs will be overwritten by the next replay. Keep independent
            # tensors for deferred backward and Lightning's metric aggregation.
            mean = _MeanLoss.apply(loss, tuple(t.clone() for t in grads), *self.loss.params)
            return mean, *stats[:len(data)-7].clone().split(1)
