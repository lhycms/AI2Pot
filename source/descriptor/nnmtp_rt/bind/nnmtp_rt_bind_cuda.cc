/*
    Copyright 2026 Hanyu Liu

    SPDX-License-Identifier: LGPL-3.0-only

    This file is part of AI2Pot.

    AI2Pot is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as
    published by the Free Software Foundation, version 3 of the License.

    AI2Pot is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public License
    along with AI2Pot. If not, see <https://www.gnu.org/licenses/>.
*/

#include <torch/torch.h>
#include <torch/extension.h>
#include <climits>
#include <vector>

#include "../include/nnMtpRt_cuda.h"


TORCH_LIBRARY(nnmtp_rt, m) {
    m.def(
        "nnMtpToEFVOp_rt("
        "int chebyshev_size, "
        "Tensor coeffs_tensor, "
        "Tensor w0_tensor, "
        "Tensor b0_tensor, "
        "Tensor w1_tensor, "
        "Tensor type_bias_tensor, "
        "int num_neurons, "
        "int alpha_moments_count, "
        "Tensor alpha_index_basic_tensor, "
        "Tensor alpha_index_times_tensor, "
        "Tensor alpha_moment_mapping_tensor, "
        "int nmus, "
        "Tensor binum_tensor, "
        "Tensor bilist_tensor, "
        "Tensor bnumneigh_tensor, "
        "Tensor bfirstneigh_tensor, "
        "Tensor brcs_tensor, "
        "Tensor btypes_tensor, "
        "Tensor type_map_tensor, "
        "int nghost, "
        "float rmax, "
        "float rmin, "
        "Tensor q_scaler_tensor, "
        "float zbl_rmax, "
        "float zbl_typewise_factor, "
        "Tensor zbl_cks_tensor, "
        "Tensor zbl_dks_tensor"
        ") -> Tensor[]");

    m.def(
        "nnMtpToEFOp_rt("
        "int chebyshev_size, "
        "Tensor coeffs_tensor, "
        "Tensor w0_tensor, "
        "Tensor b0_tensor, "
        "Tensor w1_tensor, "
        "Tensor type_bias_tensor, "
        "int num_neurons, "
        "int alpha_moments_count, "
        "Tensor alpha_index_basic_tensor, "
        "Tensor alpha_index_times_tensor, "
        "Tensor alpha_moment_mapping_tensor, "
        "int nmus, "
        "Tensor binum_tensor, "
        "Tensor bilist_tensor, "
        "Tensor bnumneigh_tensor, "
        "Tensor bfirstneigh_tensor, "
        "Tensor brcs_tensor, "
        "Tensor btypes_tensor, "
        "Tensor type_map_tensor, "
        "int nghost, "
        "float rmax, "
        "float rmin, "
        "Tensor q_scaler_tensor, "
        "float zbl_rmax, "
        "float zbl_typewise_factor, "
        "Tensor zbl_cks_tensor, "
        "Tensor zbl_dks_tensor"
        ") -> Tensor[]");
}


TORCH_LIBRARY_IMPL(nnmtp_rt, CUDA, m) {
    m.impl(
        "nnMtpToEFVOp_rt",
        [](int64_t chebyshev_size,
           const at::Tensor& coeffs_tensor,
           const at::Tensor& w0_tensor,
           const at::Tensor& b0_tensor,
           const at::Tensor& w1_tensor,
           const at::Tensor& type_bias_tensor,
           int64_t num_neurons,
           int64_t alpha_moments_count,
           const at::Tensor& alpha_index_basic_tensor,
           const at::Tensor& alpha_index_times_tensor,
           const at::Tensor& alpha_moment_mapping_tensor,
           int64_t nmus,
           const at::Tensor& binum_tensor,
           const at::Tensor& bilist_tensor,
           const at::Tensor& bnumneigh_tensor,
           const at::Tensor& bfirstneigh_tensor,
           const at::Tensor& brcs_tensor,
           const at::Tensor& btypes_tensor,
           const at::Tensor& type_map_tensor,
           int64_t nghost,
           double rmax,
           double rmin,
           const at::Tensor& q_scaler_tensor,
           double zbl_rmax,
           double zbl_typewise_factor,
           const at::Tensor& zbl_cks_tensor,
           const at::Tensor& zbl_dks_tensor)
        {
            assert(chebyshev_size <= INT_MAX);
            assert(num_neurons <= INT_MAX);
            assert(alpha_moments_count <= INT_MAX);
            assert(nmus <= INT_MAX);
            assert(nghost <= INT_MAX);

            return ai2pot::nnmtp_rt::NNMtpToEFVOpCUDA_RT(
                (int)chebyshev_size,
                coeffs_tensor,
                w0_tensor,
                b0_tensor,
                w1_tensor,
                type_bias_tensor,
                (int)num_neurons,
                (int)alpha_moments_count,
                alpha_index_basic_tensor,
                alpha_index_times_tensor,
                alpha_moment_mapping_tensor,
                (int)nmus,
                binum_tensor,
                bilist_tensor,
                bnumneigh_tensor,
                bfirstneigh_tensor,
                brcs_tensor,
                btypes_tensor,
                type_map_tensor,
                (int)nghost,
                rmax,
                rmin,
                q_scaler_tensor,
                zbl_rmax,
                zbl_typewise_factor,
                zbl_cks_tensor,
                zbl_dks_tensor);
        }
    );

    m.impl(
        "nnMtpToEFOp_rt",
        [](int64_t chebyshev_size,
           const at::Tensor& coeffs_tensor,
           const at::Tensor& w0_tensor,
           const at::Tensor& b0_tensor,
           const at::Tensor& w1_tensor,
           const at::Tensor& type_bias_tensor,
           int64_t num_neurons,
           int64_t alpha_moments_count,
           const at::Tensor& alpha_index_basic_tensor,
           const at::Tensor& alpha_index_times_tensor,
           const at::Tensor& alpha_moment_mapping_tensor,
           int64_t nmus,
           const at::Tensor& binum_tensor,
           const at::Tensor& bilist_tensor,
           const at::Tensor& bnumneigh_tensor,
           const at::Tensor& bfirstneigh_tensor,
           const at::Tensor& brcs_tensor,
           const at::Tensor& btypes_tensor,
           const at::Tensor& type_map_tensor,
           int64_t nghost,
           double rmax,
           double rmin,
           const at::Tensor& q_scaler_tensor,
           double zbl_rmax,
           double zbl_typewise_factor,
           const at::Tensor& zbl_cks_tensor,
           const at::Tensor& zbl_dks_tensor)
        {
            assert(chebyshev_size <= INT_MAX);
            assert(num_neurons <= INT_MAX);
            assert(alpha_moments_count <= INT_MAX);
            assert(nmus <= INT_MAX);
            assert(nghost <= INT_MAX);

            return ai2pot::nnmtp_rt::NNMtpToEFOpCUDA_RT(
                (int)chebyshev_size,
                coeffs_tensor,
                w0_tensor,
                b0_tensor,
                w1_tensor,
                type_bias_tensor,
                (int)num_neurons,
                (int)alpha_moments_count,
                alpha_index_basic_tensor,
                alpha_index_times_tensor,
                alpha_moment_mapping_tensor,
                (int)nmus,
                binum_tensor,
                bilist_tensor,
                bnumneigh_tensor,
                bfirstneigh_tensor,
                brcs_tensor,
                btypes_tensor,
                type_map_tensor,
                (int)nghost,
                rmax,
                rmin,
                q_scaler_tensor,
                zbl_rmax,
                zbl_typewise_factor,
                zbl_cks_tensor,
                zbl_dks_tensor);
        }
    );
}
