# FastTrainer

In an existing AI2Pot-cli MTP, NEP or NNMTP input change
`Trainer.train_speedup.use_fast_trainer` to `true`. The default is false.
Keep the usual invocation, e.g. `ai2pot-cli train --input mtp_train.jsonc`.
The following is a partial configuration.

```json
{
  "Trainer": {
    "accelerator": "gpu",
    "devices": 1,
    "train_speedup": {
      "use_fast_trainer": true,
      "use_tt": true,
      "use_cuda_graph": true,
      "use_fused_adamw": true
    }
  },
  "Dataset": {"train_speedup": {"use_tt": true}}
}
```

## CLI behavior

FastTrainer.with_lightning_io uses Lightning for setup, callbacks, validation,
logging and checkpoint management. The independent inner loop samples the same
frame order as Lightning, gathers batches from the GPU cache and replays the
training graphs. Full and partial batches are retained. AdamW, warmup, cosine
scheduling, loss weights, gradient clipping and initialization follow the same
model configuration. Small floating-point differences are expected.
Progress bars refresh in groups of batches. The CSV step interval remains
`log_every_n_steps`. FP32 uses a sticky device-side overflow flag to prevent
updates on and after a bad gradient until the epoch barrier raises an error.

The normal `lightning_logs/version_N` contains `hparams.yaml`, `metrics.csv`
and `checkpoints/` with the best three models by training loss and `last.ckpt`.
Use the same `Resume.resume_ckpt` and optional `lr_restart` settings in either
direction at epoch boundaries. Old standalone FastTrainer checkpoints lack
Lightning callback and sampler state. The CLI imports the model, optimizer,
scheduler and progress and starts a new best-model history.

The accelerated loop requires one GPU, GPU data caching, TT, CUDA Graph and
fused AdamW. For other device or switch configurations the CLI warns and
uses normal Lightning. This does not override Lightning's own constraints or
handle GPU out-of-memory errors. The CLI integration targets AI2Pot's standard
callbacks with Lightning 2.5.1; re-run the CLI's test/test_trainer_io.py
after changing Lightning. Arbitrary per-batch Lightning hooks, accumulation
and mid-epoch checkpointing are outside the CLI contract.

## Standalone Python API

`FastTrainer(max_epochs=..., log_dir=...).fit(model, datamodule)` retains the
standalone GPU shuffler, epoch-only metrics and last checkpoint. Use
`lightning_shuffle=True` for a controlled comparison with a standard shuffled
single-process DataLoader and matched initial RNG state. For Lightning file
and validation behavior use the CLI or `FastTrainer.with_lightning_io(...)`
with the CLI's Trainer arguments and callbacks.
