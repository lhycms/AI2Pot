# SPDX-License-Identifier: LGPL-3.0-only
"""Unit conversions and first-order autograd for MTP and NNMTP CUDA training."""
import torch


class _MtpTrainingLoss(torch.autograd.Function):
    """Differentiate the per-structure loss. RMSE outputs are diagnostics."""

    @staticmethod
    def forward(ctx, ops, tensors, config, zbl, weights, targets, coeffs, w0, *rest):
        # Both CUDA libraries share the leading fields. NNMTP appends b0 and w1.
        *hidden, bias = rest
        inputs = (coeffs, w0, bias, *tensors, *hidden)
        ctx.ops = ops
        loss, stats, *saved = ops.loss_forward(inputs, *config, *zbl, *weights, targets)
        ctx.config = config
        ctx.save_for_backward(*inputs, *saved)
        return loss, stats

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, grad_stats):
        *inputs, de, df, dv, schedule = ctx.saved_tensors
        grads = ctx.ops.loss_backward(inputs, *ctx.config, de, df, dv, schedule,
                                      grad_loss.contiguous())
        return (None, None, None, None, None, None, *grads)


def training_loss_tt(model, ops, scale, head, ew, fw, vw, energy, force, virial,
                     counts, ilist, degree, neighbors, rcs, types, nghost):
    if ops is None or not rcs.is_cuda:
        raise RuntimeError("TT training requires CUDA and the corresponding CUDA training library")
    if nghost.any().item():
        raise ValueError("MTP training requires local atoms only (nghost=0)")
    if model.zbl_rmax > 0 and model.zbl_typewise_factor != 0:
        if ((model.type_map_tensor < 1) | (model.type_map_tensor > 94)).any().item():
            raise ValueError("Typewise ZBL requires atomic numbers in [1, 94]")

    ce = model.conv_energy_tensor.item()
    cl = model.conv_length_tensor.item()
    cf = ce / cl

    def scaled(tensor, factor):
        return tensor.contiguous() if factor == 1.0 else (tensor * factor).contiguous()

    targets = [scaled(energy, ce), scaled(force, cf)]
    if virial is not None:
        targets.append(scaled(virial, ce))
    tensors = (model.q_scaler_tensor, model.alpha_index_basic_tensor,
               model.alpha_index_times_tensor, model.alpha_moment_mapping_tensor,
               counts.contiguous(), ilist.contiguous(), degree.contiguous(),
               neighbors.contiguous(), scaled(rcs, cl), types.contiguous(), model.type_map_tensor)
    config = (model.alpha_moments_count, model.nmus, model.chebyshev_size, scale,
              model.rmax * cl, model.rmin * cl)
    zbl = (model.zbl_rmax * cl, model.zbl_typewise_factor * cl,
           scaled(scaled(model.zbl_cks_tensor, cl), ce), model.zbl_dks_tensor / cl)
    loss, stats = _MtpTrainingLoss.apply(
        ops, tensors, config, zbl, (ew, fw, vw), targets,
        model.coeffs_tensor, *head, scaled(model.type_bias_tensor, ce))
    result = (loss, stats[:1] / ce, stats[1:2] / cf)
    if virial is not None:
        return (*result, stats[2:3] / ce)
    return result
