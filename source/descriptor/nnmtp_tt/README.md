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
