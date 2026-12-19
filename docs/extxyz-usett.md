# GPU-resident training data

For static extxyz files that fit in GPU memory, replace `ExtxyzDataModule`
with `ExtxyzUsettDataModule`. This option works with the original losses
and the TT losses of LinearMtp, NNMtp and Nep. It does not change the
model's `use_tt` setting.

```python
import lightning as L
from ai2pot.data import ExtxyzUsettDataModule
from ai2pot.models.potential_train import LitNep
from ai2pot.models.potential_train_utils import DescriptorNormCallbackBase

types = [3, 8, 40, 57]
dm = ExtxyzUsettDataModule(
    trainset_path="train.xyz", validset_path="test.xyz",
    batch_size=16, rcut=6.0, umax_num_neigh_atoms=200,
    sort=False, has_virial=True, type_map=types,
)
model = LitNep(types, fit_virial=True, rmax_radial=6.0, use_tt=True)
trainer = L.Trainer(accelerator="gpu", devices=1, max_epochs=5,
                    callbacks=[DescriptorNormCallbackBase()])
trainer.fit(model, datamodule=dm)
```

Lightning calls `setup` on the assigned GPU before the first epoch.
Each distinct file is read and cached once per data module and device.
A shared train and validation path uses only one cache. Supplying a
separate validation path allocates a second cache during fit. The test
and prediction paths are loaded for their respective stages. Each
distributed training process keeps a full cache on its own GPU.

For direct PyTorch use, create the dataset on the desired device.
The dataset defaults to FP64 like `ExtxyzDataset`. The data module
defaults to FP32 like `ExtxyzDataModule`.

```python
import torch
from ai2pot.data import ExtxyzUsettDataset

dataset = ExtxyzUsettDataset(
    "train.xyz", rcut=6.0, umax_num_neigh_atoms=200,
    torch_float_dtype=torch.float32, has_virial=True, device="cuda:0",
)
print(dataset.device, dataset.cache_bytes / 2**30, "GiB")
loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)
```

- Keep the default `num_workers=0` and `pin_memory=False`. The loader
  stacks GPU tensors. A direct `dataset[i]` lookup returns views, so
  clone a field before modifying it in place.
- The fixed neighbor width is exactly `umax_num_neigh_atoms`. Update
  the native `nblist` extension along with the Python files to get
  bounds checking before writing neighbor arrays. If the capacity is
  too small, increase it and recreate the dataset.
- For F frames, N atoms in the largest frame, and neighbor width U, the
  index and displacement arrays alone take F × N × U × 16 bytes for
  FP32 or F × N × U × 28 bytes for FP64. Reserve extra memory for the
  other fields, current batches, model, training and callbacks. The
  original ASE structures remain in CPU memory.
- Create a new dataset or data module after changes to geometry, inputs
  or preprocessing settings. Use the original classes for CPU training
  or when the full cache does not fit.
