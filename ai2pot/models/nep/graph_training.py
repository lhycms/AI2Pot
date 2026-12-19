# SPDX-License-Identifier: LGPL-3.0-only
"""CUDA graph replay for fixed-shape, GPU-resident NEP training."""
from ai2pot.fromcc import nep_tt
from .._training_graph import _GraphLoss, _TrainingGraph


class _NepLoss(_GraphLoss):
    ops = nep_tt

    def _parameters(self, model):
        return (model.coeffs_tensor, model.w0_tensor, model.b0_tensor,
                model.w1_tensor, model.type_bias_tensor), 1.0

    def _inputs(self, batch):
        m = self.model
        coeffs, w0, b0, w1, bias = self.params
        inputs = (coeffs, w0, bias, m.q_scaler_tensor, *batch[:6], m.type_map_tensor, b0, w1)
        config = (m.n_radial_basis, m.n_angular_basis, m.l_max, m.chebyshev_size,
                  m.rmax_radial, m.rmax_angular)
        return inputs, config


class NepGraph(_TrainingGraph):
    """Capture NEP loss, mean gradients and EMA clipping for full and tail batches.

    Pass a CUDA dataset in ExtxyzDataset order, in native units with no ghosts.
    Use a single stream and recreate after changing model configuration or data.
    Call step with a dedicated fused capturable AdamW, or backward followed by
    an external update. All five parameters must be trainable.
    """

    loss_type = _NepLoss
    trim_neighbors = True
