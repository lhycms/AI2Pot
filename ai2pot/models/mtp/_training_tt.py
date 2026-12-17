# SPDX-License-Identifier: LGPL-3.0-only
"""Supply the MTP descriptor tables to the shared CUDA training loss."""
from .._training_tt import training_loss_tt as _training_loss_tt


def training_loss_tt(model, ops, scale, head, *args):
    shape = (model.alpha_moments_count, model.nmus, model.chebyshev_size, scale)
    tables = (model.alpha_index_basic_tensor, model.alpha_index_times_tensor,
              model.alpha_moment_mapping_tensor)
    return _training_loss_tt(model, ops, head, shape, (model.rmax, model.rmin), tables, *args)
