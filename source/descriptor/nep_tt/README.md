# NEP CUDA training

Build with `-DTORCH_OP=ON -DUSE_CUDA=ON`. The `nep_tt_bind_cuda` target
installs `libnep_tt_bind_cuda.so` in `ai2pot/_lib`. The default training
loss still works on installations without this optional library.

## Using the loss

```python
from ai2pot.models.nep.nep import Nep

model = Nep([3, 8, 40, 57], rmax_radial=6., rmax_angular=4.,
            fit_virial=True, use_tt=True).cuda()
# batch is a CUDA batch from ExtxyzDataset with has_virial=True.
energy, forces, virial = batch[7:]
loss, e_rmse, f_rmse, v_rmse = model(0.1, 50., 0.1, energy, forces, virial, *batch[:7])
loss.mean().backward()
model.use_tt = False  # select the original loss for subsequent forward calls
```

Set `LitNep(..., use_tt=True)` for Lightning, or set `lit.model.use_tt`
on an existing module. Both constructors default to `False`. Explicit
prediction methods always select the named implementation.

| Targets | Original | CUDA TT |
| --- | --- | --- |
| Energy and forces | `predict_ef_loss` | `predict_ef_loss_tt` |
| Energy, forces and virial | `predict_loss` | `predict_loss_tt` |

Both pairs use the same arguments and return shapes. For EF, omit the
virial weight and target. Backpropagate through the first output, the
weighted per-structure MSE. The remaining outputs report RMSE. TT supports
first-order gradients for the radial and angular coefficients, `w0`,
`b0`, `w1` and the type bias. It expects local training batches
(`nghost=0`) and FP32 or FP64 tensors on one CUDA device.

## Implementation and validation

The forward pass uses the `nep_rt` device kernels on the current PyTorch
stream. The backward pass contracts the force and virial residuals into
one displacement direction per neighbour. Each CUDA block evaluates one
site, caching both cutoffs' basis values and derivatives in tiles. The
angular calculation differentiates harmonics of the unit vector and
weighted sums of squared moments. NEP and NNMTP share the backward pass
for the single hidden layer in `../training_tt/neural_seed.cuh`.

Run `python test/models/nep/test_nep_tt.py` in a CUDA environment. The
test checks both loss modes, nonuniform upstream weights, padded batches,
cutoffs, tiled neighbours, FP32/FP64 and TorchScript export. It also checks
FP64 finite differences separately for radial coefficients, angular
coefficients and every network parameter group.
