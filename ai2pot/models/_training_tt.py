# SPDX-License-Identifier: LGPL-3.0-only
"""Unit conversions and first-order autograd for CUDA training losses."""
import torch


class _TrainingLoss(torch.autograd.Function):
    """Differentiate the per-structure loss. RMSE outputs are diagnostics."""

    @staticmethod
    def forward(ctx, ops, tensors, config, zbl, weights, targets, coeffs, w0, *rest):
        # Neural models append the hidden bias and output weights.
        *hidden, bias = rest
        inputs = (coeffs, w0, bias, *tensors, *hidden)
        ctx.num_inputs = len(inputs)
        ctx.ops = ops
        loss, stats, *saved = ops.loss_forward(inputs, *config, *zbl, *weights, targets)
        ctx.config = config
        ctx.save_for_backward(*inputs, *saved)
        return loss, stats

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, grad_stats):
        # MTP additionally saves its product schedule after the residuals.
        tensors = ctx.saved_tensors
        inputs = tensors[:ctx.num_inputs]
        state = tensors[ctx.num_inputs:]
        grads = ctx.ops.loss_backward(inputs, *ctx.config, *state, grad_loss.contiguous())
        return (None, None, None, None, None, None, *grads)


def training_loss_tt(model, ops, head, shape, cutoffs, tables, ew, fw, vw, energy, force,
                     virial, counts, ilist, degree, neighbors, rcs, types, nghost):
    if ops is None or not rcs.is_cuda:
        raise RuntimeError("TT training requires CUDA and the corresponding CUDA training library")
    if nghost.any().item():
        raise ValueError("TT training requires local atoms only (nghost=0)")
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
    tensors = (model.q_scaler_tensor, *tables,
               counts.contiguous(), ilist.contiguous(), degree.contiguous(),
               neighbors.contiguous(), scaled(rcs, cl), types.contiguous(), model.type_map_tensor)
    config = (*shape, cutoffs[0] * cl, cutoffs[1] * cl)
    zbl = (model.zbl_rmax * cl, model.zbl_typewise_factor * cl,
           scaled(scaled(model.zbl_cks_tensor, cl), ce), model.zbl_dks_tensor / cl)
    loss, stats = _TrainingLoss.apply(
        ops, tensors, config, zbl, (ew, fw, vw), targets,
        model.coeffs_tensor, *head, scaled(model.type_bias_tensor, ce))
    result = (loss, stats[:1] / ce, stats[1:2] / cf)
    if virial is not None:
        return (*result, stats[2:3] / ce)
    return result
