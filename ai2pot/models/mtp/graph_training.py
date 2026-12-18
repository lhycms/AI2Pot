# SPDX-License-Identifier: LGPL-3.0-only
"""CUDA graph replay for fixed-shape, GPU-resident LinearMtp training."""
import torch

from ai2pot.fromcc import mtpr_tt


class LinearMtpGraph:
    """Gather a minibatch, differentiate its mean TT loss and clip gradients.

    Supply the full CUDA dataset in ExtxyzDataset order, with optional
    virials last. Use one instance per training run. Keep the model, dataset
    and their storage fixed and use a single stream. Call optimizer.step()
    after backward(). Each call replaces the previous parameter gradients.
    The optimizer and LR scheduler remain under caller control.
    """

    def __init__(self, model, dataset, batch_size, *, capture_stream=None):
        self.params = (model.coeffs_tensor, model.linear_coeffs_tensor, model.type_bias_tensor)
        p = self.params[0]
        if not p.is_cuda or not model.use_tt or mtpr_tt is None:
            raise ValueError("LinearMtpGraph requires CUDA and use_tt=True")
        if not all(x.requires_grad for x in self.params):
            raise ValueError("Graph training requires all three parameters to be trainable")
        if model.conv_energy_tensor.item() != 1 or model.conv_length_tensor.item() != 1:
            raise ValueError("Graph training requires native units")
        if model.zbl_rmax > 0 and model.zbl_typewise_factor != 0:
            if ((model.type_map_tensor < 1) | (model.type_map_tensor > 94)).any().item():
                raise ValueError("Typewise ZBL requires atomic numbers in [1, 94]")
        n = len(dataset[0])
        if not 1 <= batch_size <= n or len(dataset) < 9 + int(model.fit_virial):
            raise ValueError("Invalid batch size or missing targets")
        if any(x.device != p.device or len(x) != n for x in dataset):
            raise ValueError("Dataset must share frame count and CUDA device")
        if dataset[6].any().item():
            raise ValueError("Graph training requires local atoms only")
        self.data = (*dataset[:6], *dataset[7:9 + int(model.fit_virial)])
        self.model = model
        # Keep captured allocations alive even if the caller moves the module.
        self._storage = tuple(x.detach() for x in (*self.params, *model.buffers(), *self.data))
        self.weights = p.new_zeros(3)
        self.ema = p.new_full((), float('nan'))
        self.graphs = {}
        self.updates = {}
        self.optimizer = None
        with torch.cuda.device(p.device):
            # Reuse a side stream across runs to share the cuBLAS workspace.
            stream = capture_stream if capture_stream is not None else torch.cuda.Stream()
            if stream.device != p.device or stream == torch.cuda.default_stream():
                raise ValueError("Capture requires a non-default stream on the model device")
            self._stream = stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for size in sorted({batch_size, n % batch_size} - {0}):
                    index = torch.arange(size, device=p.device)
                    self._run(index)
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    try:
                        outputs = self._run(index)
                    finally:
                        graph.capture_end()
                    self.graphs[size] = graph, index, outputs
                self.ema.fill_(float('nan'))
            torch.cuda.current_stream().wait_stream(stream)

    @torch.no_grad()
    def _run(self, index):
        m = self.model
        batch = [x.index_select(0, index) for x in self.data]
        inputs = (*self.params, m.q_scaler_tensor, m.alpha_index_basic_tensor,
                  m.alpha_index_times_tensor, m.alpha_moment_mapping_tensor,
                  *batch[:6], m.type_map_tensor)
        config = (m.alpha_moments_count, m.nmus, m.chebyshev_size, m.scaling, m.rmax, m.rmin)
        loss, _, *state = mtpr_tt.loss_forward_device_weights(
            inputs, *config, m.zbl_rmax, m.zbl_typewise_factor,
            m.zbl_cks_tensor, m.zbl_dks_tensor, 0., 0., 0., [*batch[6:], self.weights])
        grads = mtpr_tt.loss_backward(inputs, *config, *state, torch.full_like(loss, 1 / len(index)))
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        torch._foreach_mul_(grads, (1e10 / (norm + 1e-6)).clamp_max(1.))
        self.ema.copy_(torch.where(self.ema.isnan(), norm, .9*self.ema + .1*norm))
        clipped_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
        torch._foreach_mul_(grads, (self.ema.clamp_max(10.) / (clipped_norm + 1e-6)).clamp_max(1.))
        return loss, norm.isfinite(), grads

    def backward(self, indices, weights):
        """Use CUDA int64 frame indices and three E/F/V weights. Return detached losses."""
        if (indices.ndim != 1 or indices.dtype != torch.long or indices.device != self.weights.device
                or len(indices) not in self.graphs):
            raise ValueError("Expected CUDA int64 indices of full or tail batch size")
        if any(p.data_ptr() != saved.data_ptr() for p, saved in zip(self.params, self._storage)):
            raise RuntimeError("Recreate LinearMtpGraph after moving parameters")
        graph, index, (loss, finite, grads) = self.graphs[len(indices)]
        index.copy_(indices)
        values = torch.as_tensor(weights, dtype=self.weights.dtype)
        if values.shape != (3,):
            raise ValueError("Expected three E/F/V weights")
        self.weights.copy_(values, non_blocking=True)
        graph.replay()
        if not finite.item():
            raise RuntimeError("Non-finite LinearMtp gradient norm")
        for p, grad in zip(self.params, grads):
            p.grad = grad
        return loss.clone()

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
        loss = self.backward(indices, weights)
        # The fused tensor-LR kernel requires FP32 rates even for doubles.
        # Keep the original Python scalar on the FP64 path.
        if self.weights.dtype == torch.float64:
            optimizer.step()
        elif not self.updates:
            optimizer.step()
            self._capture_updates(group)
        else:
            self.lr.fill_(rate)
            self.updates[len(indices)].replay()
        return loss

    def _capture_updates(self, group):
        rate = group['lr']
        saved = [p.grad for p in self.params]
        with torch.cuda.device(self.weights.device):
            stream = self._stream
            stream.wait_stream(torch.cuda.current_stream())
            try:
                group['lr'] = self.lr
                with torch.cuda.stream(stream):
                    for size, (_, _, (_, _, grads)) in self.graphs.items():
                        for p, g in zip(self.params, grads):
                            p.grad = g
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin()
                        try:
                            self.optimizer.step()
                        finally:
                            graph.capture_end()
                        self.updates[size] = graph
            finally:
                torch.cuda.current_stream().wait_stream(stream)
                group['lr'] = rate
                for p, g in zip(self.params, saved):
                    p.grad = g
