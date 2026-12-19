# NNMtp CUDA training

Build with `-DTORCH_OP=ON -DUSE_CUDA=ON` and set `-DMAX_MTP_LEVEL` high
enough for the model, for example `-DMAX_MTP_LEVEL=20` for level 18.
The `nnmtp_tt_bind_cuda` target installs `libnnmtp_tt_bind_cuda.so` in
`ai2pot/_lib`. It shares the level setting and capacity table in
`nnmtp/gpu/include/mtpUtilities.cuh` with the original NNMTP operators.

## Selecting the training loss

```python
from ai2pot.models.mtp.nn_mtp import NNMtp

model = NNMtp([3, 8, 40, 57], mtp_level=18, num_neurons=30,
              fit_virial=True, use_tt=True).cuda()
# Use a CUDA batch from ExtxyzDataset with has_virial=True.
energy, forces, virial = batch[7:]
loss, e_rmse, f_rmse, v_rmse = model(0.1, 50., 0.1, energy, forces, virial, *batch[:7])
loss.mean().backward()
model.use_tt = False  # subsequent forward calls use the original loss
```

`NNMtp` and `LitNNMtp` both default to `use_tt=False`. Switch an existing
Lightning model with `lit.model.use_tt = True`. Explicit method calls
always select the named implementation.

| Training targets | Original | CUDA TT |
| --- | --- | --- |
| Energy and forces | `predict_ef_loss` | `predict_ef_loss_tt` |
| Energy, forces and virial | `predict_loss` | `predict_loss_tt` |

The EF methods omit the virial weight, target and RMSE. Backpropagate
through the per-structure weighted MSE in the first output. The RMSE
outputs are for monitoring. TT supports first-order parameter gradients,
FP32 and FP64, the native moment tables and local training batches with
`nghost=0`. It requires the CUDA library and all tensors on one GPU.
Inference and export keep their original paths.

## Implementation and tests

The forward pass uses the `nnmtp_rt` device kernels. The backward pass
shares moment differentiation with `mtpr_tt`. Each site evaluates the
hidden preactivation and its directional derivative along the force and
virial residuals. Differentiating both through tanh gives gradients for
`w0`, `b0`, `w1` and the two adjoints needed for the radial coefficients.
The energy residual supplies the type bias gradient.

Run `python test/models/mtp/test_linear_mtp_tt.py --nnmtp` on a CUDA
build with level 20. For a reduced build add the matching argument,
for example `--max-mtp-level 16`. The suite checks both losses, all
five parameter gradients and TorchScript export. Level 16 also exercises
a directional finite difference. Omit `--nnmtp` for the linear regression.

## Replaying a GPU-resident training loop

For a fixed, local-atom dataset, use `NNMtpGraph` in a single-GPU Python
loop. Prepare the model's normalization and move the model and the full
training set to the same device first. The example assumes at least 16
frames and the field order returned by `ExtxyzDataset`.

```python
import torch
from ai2pot.models.mtp.graph_training import NNMtpGraph

model.train()
model.use_tt = True
batch_size = 16
graph = NNMtpGraph(model, train_tensors, batch_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.,
                              fused=True, capturable=True)
for epoch in range(5):
    order = torch.randperm(len(train_tensors[0]), device=train_tensors[0].device)
    for indices in order.split(batch_size):
        losses = graph.step(indices, (0.1, 50., 0.1), optimizer)
        # Optionally advance a learning-rate scheduler here.
```

Each step gathers the selected frames, computes the gradient of the mean
loss, checks its norm, applies EMA clipping and updates all five parameters.
The returned per-frame losses are detached. Supply three weights even
for EF (the third is ignored). They can change at each step. The full
and final partial batch sizes have distinct captures. For a different
optimizer call `graph.backward(indices, weights)` then `optimizer.step()`.
The graph replaces gradients on every call and maintains its own clipping
EMA. Do not accumulate gradients or clip a second time.

Use native units and one stream. Keep the data, model configuration and
storage fixed. Recreate the graph after replacing any of them. Use a
dedicated single-group AdamW without hooks for `graph.step`. Only its
Python scalar learning rate may vary. Initialize a fresh graph for each
training run. Account for one-time capture time and extra GPU memory.
Setting `use_tt=True` alone keeps normal eager or Lightning execution.

With FP32 and eight Chebyshev terms, graph replay reuses a product schedule
and saves moments, their adjoints and hidden activations until backward.
Other TT configurations use the general kernels inside the graph. FP64
uses an eager AdamW update to preserve scalar learning-rate precision.
The graph path requires a matching build of the TT library.

Run `python test/models/mtp/test_linear_mtp_graph.py --nnmtp` to compare
losses, gradients, clipping, tail batches and optimizer updates. The
`--max-mtp-level` option selects tests for smaller CUDA builds.
