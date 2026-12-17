# LinearMtp CUDA training

Build AI2Pot with `TORCH_OP=ON` and `USE_CUDA=ON`. The target
`mtpr_tt_bind_cuda` installs `libmtpr_tt_bind_cuda.so` in `ai2pot/_lib`.
The extension compiles the EF/EFV device kernels and product schedule
from the `mtpr_rt` headers into its own library.

TT and the original MTP operators share the CMake setting `-DMAX_MTP_LEVEL`
and the capacity table in `mtpr/gpu/include/mtp_utilities.cuh`. A model
above the compiled limit is rejected before the TT kernels launch.

## Selecting a loss

```python
from ai2pot.models.mtp.linear_mtp import LinearMtp

model = LinearMtp([3, 8, 40, 57], fit_virial=True, mtp_level=18, use_tt=True).cuda()
# batch is a CUDA batch from ExtxyzDataset with has_virial=True.
geometry = batch[:7]
energy, forces, virial = batch[7:]
args = (0.1, 50., 0.1, energy, forces, virial, *geometry)
loss, e_rmse, f_rmse, v_rmse = model(*args)
loss.mean().backward()
model.use_tt = False  # subsequent forward calls use the original operator
```

`LitLinearMtp(..., use_tt=True)` selects the same path for Lightning.
For an existing Lightning module, set `lit.model.use_tt`. Both classes
default to `False`. Explicit calls always use the named implementation.

| Training targets | Original | CUDA TT |
| --- | --- | --- |
| Energy and forces | `predict_ef_loss` | `predict_ef_loss_tt` |
| Energy, forces and virial | `predict_loss` | `predict_loss_tt` |

Both method pairs accept the same arguments and return the same shapes.
For EF omit the virial weight and target. Backpropagate through the first
output (per-structure weighted MSE). The other outputs are RMSE metrics.
The operator computes first-order gradients for radial coefficients,
linear coefficients and type biases. It accepts the model's native
moment tables, FP32/FP64 tensors on one CUDA device, and local training
batches with `nghost=0`. Missing CUDA support raises an error when TT is
requested. Inference and serialized model exports keep their original paths.

## Checking a build

Run `python test/models/mtp/test_linear_mtp_tt.py` from the repository root
in a CUDA environment. The test compares both losses and all three
parameter gradients and checks a directional finite difference.
For a reduced build, pass the matching limit, for example
`python test/models/mtp/test_linear_mtp_tt.py --max-mtp-level 16`
for `-DMAX_MTP_LEVEL=16`. This also tests rejection of the next level.
