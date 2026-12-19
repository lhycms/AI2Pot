# SPDX-License-Identifier: LGPL-3.0-only
"""CUDA graph replay for fixed-shape, GPU-resident MTP training."""
import torch

from ai2pot.fromcc import mtpr_tt, nnmtp_tt
from .._training_graph import _GraphLoss, _TrainingGraph


class _MtpLoss(_GraphLoss):
    def _inputs(self, batch):
        m = self.model
        coeffs, weights, *hidden, bias = self.params
        inputs = (coeffs, weights, bias, m.q_scaler_tensor, m.alpha_index_basic_tensor,
                  m.alpha_index_times_tensor, m.alpha_moment_mapping_tensor,
                  *batch[:6], m.type_map_tensor, *hidden)
        config = (m.alpha_moments_count, m.nmus, m.chebyshev_size, self.scale, m.rmax, m.rmin)
        return inputs, config


class _LinearMtpLoss(_MtpLoss):
    ops = mtpr_tt

    def _parameters(self, model):
        self.cache_sites = model.coeffs_tensor.dtype == torch.float32 and model.chebyshev_size == 8
        return (model.coeffs_tensor, model.linear_coeffs_tensor, model.type_bias_tensor), model.scaling


class _NNMtpLoss(_MtpLoss):
    ops = nnmtp_tt

    def _parameters(self, model):
        self.cache_sites = model.coeffs_tensor.dtype == torch.float32 and model.chebyshev_size == 8
        return (model.coeffs_tensor, model.w0_tensor, model.b0_tensor,
                model.w1_tensor, model.type_bias_tensor), 1.0


class LinearMtpGraph(_TrainingGraph):
    """Graph replay for LinearMtp with a fixed GPU dataset and EMA clipping."""

    loss_type = _LinearMtpLoss


class NNMtpGraph(_TrainingGraph):
    """Graph replay for NNMtp with a fixed GPU dataset and EMA clipping.

    Call step(indices, weights, optimizer) with a dedicated fused capturable
    AdamW, or backward(indices, weights) followed by an external update.
    Each call replaces gradients. Recreate the graph when changing the model
    configuration, data, or optimizer storage. Only single-stream training
    in native units with all five parameters trainable is supported.
    """

    loss_type = _NNMtpLoss
