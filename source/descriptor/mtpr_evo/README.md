# Linear MTP Evo TT

Evo is an opt-in descriptor family for LinearMtp and LitLinearMtp. Keep
`use_tt=True` and set `use_evo=True`. The default `use_evo=False` leaves the
original parameter tables and prediction methods unchanged. For AI2Pot-cli
ca4e19fe apply [cli.patch](cli.patch) in the CLI checkout. Keep
`Trainer.train_speedup.use_tt` enabled and add the following fields to
`Model` in the existing GST training configuration.

```json
{
  "mtp_level": 20,
  "use_evo": true,
  "evo_basis": "hybrid"
}
```

At level 18 use `"legendre"`. Old Evo checkpoints without `evo_basis` use
the original Legendre tables. Continue training with the same basis and
level. Experimental v1 power tables require the archived generator.

## Descriptors

The generator in `ai2pot/models/mtp/_evo.py` enumerates symmetric Cartesian
components by radial channel. Ranks are capped at (3,3,3,3,2) and (4,4,3,3,3).
A pair contracts two channels against integer multiples of the Legendre
polynomial of their bond angle. Its scalar and density-weighted forms
connect all channels up to the lower rank. The paired variant also
multiplies different angular orders or channel pairs. Hybrid adds
`v_iᵀ (3 M_j − ρ_j I) v_k` using first moments v, second moments M and
scalar densities ρ. Intermediate vector components remain outside the
scalar mapping.

| Level | evo_basis | Moments | Scalar descriptors | Maximum body order |
|---|---|---:|---:|---:|
| 18 | legendre | 414 | 329 | 11 |
| 20 | legendre | 536 | 411 | 13 |
| 20 | paired | 681 | 556 | 13 |
| 20 | hybrid | 831 | 631 | 13 |

Balanced powers of a scalar density reach degree 10 or 12 in neighbour
sums. Counting the centre gives these upper bounds. Repeated neighbour
indices are allowed. Angular contractions cover only a subset of those
orders. Build with MAX_MTP_LEVEL=20 for all variants.

## Execution

The regular EF/EFV TT losses use the shared CUDA training library. CPU
evaluation uses the existing MTP reference operators on the same tables.
The explicit methods are `predict_ef_loss_evo_tt`, `predict_loss_evo_tt`,
`predict_ef_evo_tt` and `predict_efv_evo_tt`.

CMake builds `libmtpr_evo_bind_cuda.so` alongside the TT library. For a
single FP32 EFV frame with eight Chebyshev terms this optional library
shares the RT forward and TT mixed derivative. The frame reduction and
gradient buffers avoid three single-row matrix products. In the CLI
FastTrainer loop, Triton gathers a frame and fuses EMA clipping, metric
accumulation and AdamW. One upload supplies up to 64 control rows and
a graph may replay eight consecutive **individual** optimizer updates.
Logging and epoch boundaries flush pending rows. The original optimizer
owns the state tensors and the first step after restore.

An absent Evo library uses the general graph loss. Missing Triton imports,
EF-only, FP64, larger batches or incompatible layouts use regular TT graph
replay. The fused path assumes contiguous cached arrays, at most 341
padded atoms, at most 1024 entries in each parameter tensor and at most
2²⁴ frames. The CLI must enable FastTrainer, TT, CUDA Graph, fused AdamW
and the resident dataset. Reduction order can change FP32 trajectories.

Run `test/models/mtp/test_evo_tables.py` for body order and invariance.
On a CUDA host, run `test_linear_mtp_evo.py`, `test_evo_step.py` and
`test_evo_resume.py` in that directory as scripts. The step test requires
Triton. Resume comparisons fix sampler order to isolate optimizer state.

## Experimental replay for the original LinearMtp

With the current Python package and CUDA library, set the environment variable
`AI2POT_MTP_REPLAY=1` before launching a FastTrainer run with Lightning I/O,
a resident CUDA dataset, TT, CUDA Graph and fused AdamW. Keep `use_evo=False`.
The switch defaults to off and does not change checkpoint fields or inference.
Rebuild the optional `mtpr_evo_bind_cuda` target when changing the extension.

This path uses the original MTP tables and the existing data and sampler.
It groups contractions by destination and depth. A reverse product contributes
to both operands even if they are identical. Each minibatch, including a
short final batch, contributes one mean gradient, clipping step and optimizer
update. Small batches may share a graph replay. The scheduler still advances
once per update. FP32 reductions have a different summation order. Short
trajectory checks do not imply identical long-run RMSE.

The specialized implementation targets the standard levels 2 through 20,
FP32, eight Chebyshev terms, EF or EFV, and at most 1024 parameters across
the three tensors. The resident dataset must have contiguous tensors, at
most 65535 structures and fit the TT indexing bounds. Unsupported layouts,
AMSGrad, maximize and missing replay operators keep the regular TT path.
Use the regular path for consumers of per-step parameter gradients. The
replay kernel updates optimizer state directly and does not publish new
`param.grad` tensors on every replay. Run
`python test/models/mtp/test_original_replay.py` with a level-20 build to
check the packed tables, loss, gradients, updates and epoch-boundary resume.
