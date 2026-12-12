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

#include <ATen/ATen.h>
#include <torch/torch.h>
#include <vector>

#include "../include/nepRt_cuda.h"
#include "../gpu/include/nepRt_torch_launcher.h"


namespace ai2pot {
namespace nep_rt {

// 1. nepRt_torch_launcher.cu
// 1.1. find_efv_nep_rt_torch_launcher()
extern template void ai2pot::nep_rt::find_efv_nep_rt_torch_launcher<float>(
    float *d_betot_ptr,
    float (*d_bforce)[3],
    float *d_bvirial,
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const float *d_coeffs,
    const float *d_w0,
    const float *d_b0,
    const float *d_w1,
    const float *d_type_bias,
    int batch_size,
    int natoms_pad,
    int *d_binum,
    int *d_bilist,
    int *d_bnumneigh,
    int *d_bfirstneigh,
    const float (*d_brcs)[3],
    int *d_btypes,
    int ntypes,
    int *d_type_map,
    int umax_num_neigh_atoms,
    int nghost,
    float rmax_radial,
    float rmax_angular,
    const float *d_q_scaler,
    float zbl_rmax,
    float zbl_typewise_factor,
    const float *d_zbl_cks,
    const float *d_zbl_dks);

extern template void ai2pot::nep_rt::find_efv_nep_rt_torch_launcher<double>(
    double *d_betot_ptr,
    double (*d_bforce)[3],
    double *d_bvirial,
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const double *d_coeffs,
    const double *d_w0,
    const double *d_b0,
    const double *d_w1,
    const double *d_type_bias,
    int batch_size,
    int natoms_pad,
    int *d_binum,
    int *d_bilist,
    int *d_bnumneigh,
    int *d_bfirstneigh,
    const double (*d_brcs)[3],
    int *d_btypes,
    int ntypes,
    int *d_type_map,
    int umax_num_neigh_atoms,
    int nghost,
    double rmax_radial,
    double rmax_angular,
    const double *d_q_scaler,
    double zbl_rmax,
    double zbl_typewise_factor,
    const double *d_zbl_cks,
    const double *d_zbl_dks);


// 1.2. find_ef_nep_rt_torch_launcher()
extern template void ai2pot::nep_rt::find_ef_nep_rt_torch_launcher<float>(
    float *d_betot_ptr,
    float (*d_bforce)[3],
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const float *d_coeffs,
    const float *d_w0,
    const float *d_b0,
    const float *d_w1,
    const float *d_type_bias,
    int batch_size,
    int natoms_pad,
    int *d_binum,
    int *d_bilist,
    int *d_bnumneigh,
    int *d_bfirstneigh,
    const float (*d_brcs)[3],
    int *d_btypes,
    int ntypes,
    int *d_type_map,
    int umax_num_neigh_atoms,
    int nghost,
    float rmax_radial,
    float rmax_angular,
    const float *d_q_scaler,
    float zbl_rmax,
    float zbl_typewise_factor,
    const float *d_zbl_cks,
    const float *d_zbl_dks);

extern template void ai2pot::nep_rt::find_ef_nep_rt_torch_launcher<double>(
    double *d_betot_ptr,
    double (*d_bforce)[3],
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const double *d_coeffs,
    const double *d_w0,
    const double *d_b0,
    const double *d_w1,
    const double *d_type_bias,
    int batch_size,
    int natoms_pad,
    int *d_binum,
    int *d_bilist,
    int *d_bnumneigh,
    int *d_bfirstneigh,
    const double (*d_brcs)[3],
    int *d_btypes,
    int ntypes,
    int *d_type_map,
    int umax_num_neigh_atoms,
    int nghost,
    double rmax_radial,
    double rmax_angular,
    const double *d_q_scaler,
    double zbl_rmax,
    double zbl_typewise_factor,
    const double *d_zbl_cks,
    const double *d_zbl_dks);


namespace {

void check_rt_inputs(const at::Tensor& coeffs_tensor,
                     const at::Tensor& w0_tensor,
                     const at::Tensor& b0_tensor,
                     const at::Tensor& w1_tensor,
                     const at::Tensor& type_bias_tensor,
                     const at::Tensor& binum_tensor,
                     const at::Tensor& bilist_tensor,
                     const at::Tensor& bnumneigh_tensor,
                     const at::Tensor& bfirstneigh_tensor,
                     const at::Tensor& brcs_tensor,
                     const at::Tensor& btypes_tensor,
                     const at::Tensor& type_map_tensor,
                     const at::Tensor& q_scaler_tensor)
{
    const at::Tensor all_tensors[] = {
        coeffs_tensor,
        w0_tensor,
        b0_tensor,
        w1_tensor,
        type_bias_tensor,
        binum_tensor,
        bilist_tensor,
        bnumneigh_tensor,
        bfirstneigh_tensor,
        brcs_tensor,
        btypes_tensor,
        type_map_tensor,
        q_scaler_tensor};

    for (const at::Tensor& tensor : all_tensors) {
        TORCH_CHECK(tensor.is_cuda(),
                    "nep_rt: all input tensors must be CUDA tensors.");
        TORCH_CHECK(tensor.is_contiguous(),
                    "nep_rt: all input tensors must be contiguous.");
    }

    TORCH_CHECK((brcs_tensor.scalar_type() == at::kFloat)
                || (brcs_tensor.scalar_type() == at::kDouble),
                "nep_rt: brcs_tensor must be float32 or float64.");
    TORCH_CHECK(coeffs_tensor.scalar_type() == brcs_tensor.scalar_type(),
                "nep_rt: coeffs_tensor dtype must match brcs_tensor.");
    TORCH_CHECK(w0_tensor.scalar_type() == brcs_tensor.scalar_type(),
                "nep_rt: w0_tensor dtype must match brcs_tensor.");
    TORCH_CHECK(b0_tensor.scalar_type() == brcs_tensor.scalar_type(),
                "nep_rt: b0_tensor dtype must match brcs_tensor.");
    TORCH_CHECK(w1_tensor.scalar_type() == brcs_tensor.scalar_type(),
                "nep_rt: w1_tensor dtype must match brcs_tensor.");
    TORCH_CHECK(type_bias_tensor.scalar_type() == brcs_tensor.scalar_type(),
                "nep_rt: type_bias_tensor dtype must match brcs_tensor.");
    TORCH_CHECK(q_scaler_tensor.scalar_type() == brcs_tensor.scalar_type(),
                "nep_rt: q_scaler_tensor dtype must match brcs_tensor.");

    TORCH_CHECK(binum_tensor.scalar_type() == at::kInt,
                "nep_rt: binum_tensor must be int32.");
    TORCH_CHECK(bilist_tensor.scalar_type() == at::kInt,
                "nep_rt: bilist_tensor must be int32.");
    TORCH_CHECK(bnumneigh_tensor.scalar_type() == at::kInt,
                "nep_rt: bnumneigh_tensor must be int32.");
    TORCH_CHECK(bfirstneigh_tensor.scalar_type() == at::kInt,
                "nep_rt: bfirstneigh_tensor must be int32.");
    TORCH_CHECK(btypes_tensor.scalar_type() == at::kInt,
                "nep_rt: btypes_tensor must be int32.");
    TORCH_CHECK(type_map_tensor.scalar_type() == at::kInt,
                "nep_rt: type_map_tensor must be int32.");
}

}   // namespace


template <typename CoordType>
static std::vector<at::Tensor> nep_to_efv_rt_impl(
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    const at::Tensor& coeffs_tensor,
    const at::Tensor& w0_tensor,
    const at::Tensor& b0_tensor,
    const at::Tensor& w1_tensor,
    const at::Tensor& type_bias_tensor,
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& type_map_tensor,
    int nghost,
    double rmax_radial,
    double rmax_angular,
    const at::Tensor& q_scaler_tensor,
    double zbl_rmax,
    double zbl_typewise_factor,
    const at::Tensor& zbl_cks_tensor,
    const at::Tensor& zbl_dks_tensor)
{
    const int batch_size = (int)binum_tensor.size(0);
    const int natoms_pad = (int)bnumneigh_tensor.size(1);
    const int umax_num_neigh_atoms = (int)bfirstneigh_tensor.size(2);
    const int ntypes = (int)type_map_tensor.size(0);
    const int num_neurons = (int)(w1_tensor.size(0) / ntypes);

    at::TensorOptions float_options = brcs_tensor.options();

    at::Tensor betot_tensor = at::zeros({batch_size}, float_options);
    at::Tensor bforce_tensor = at::zeros({batch_size, natoms_pad + nghost, 3}, float_options);
    at::Tensor bvirial_tensor = at::zeros({batch_size, 9}, float_options);

    CoordType* betot = betot_tensor.data_ptr<CoordType>();
    CoordType (*bforce)[3] = (CoordType (*)[3])bforce_tensor.data_ptr<CoordType>();
    CoordType* bvirial = bvirial_tensor.data_ptr<CoordType>();
    CoordType* coeffs = coeffs_tensor.data_ptr<CoordType>();
    CoordType* w0 = w0_tensor.data_ptr<CoordType>();
    CoordType* b0 = b0_tensor.data_ptr<CoordType>();
    CoordType* w1 = w1_tensor.data_ptr<CoordType>();
    CoordType* type_bias = type_bias_tensor.data_ptr<CoordType>();
    CoordType (*brcs)[3] = (CoordType (*)[3])brcs_tensor.data_ptr<CoordType>();
    CoordType* q_scaler = q_scaler_tensor.data_ptr<CoordType>();
    CoordType* zbl_cks = zbl_cks_tensor.data_ptr<CoordType>();
    CoordType* zbl_dks = zbl_dks_tensor.data_ptr<CoordType>();

    int* binum = binum_tensor.data_ptr<int>();
    int* bilist = bilist_tensor.data_ptr<int>();
    int* bnumneigh = bnumneigh_tensor.data_ptr<int>();
    int* bfirstneigh = bfirstneigh_tensor.data_ptr<int>();
    int* btypes = btypes_tensor.data_ptr<int>();
    int* type_map = type_map_tensor.data_ptr<int>();

    find_efv_nep_rt_torch_launcher<CoordType>(
        betot,
        bforce,
        bvirial,
        chebyshev_size,
        n_radial_basis,
        n_angular_basis,
        l_max,
        num_neurons,
        coeffs,
        w0,
        b0,
        w1,
        type_bias,
        batch_size,
        natoms_pad,
        binum,
        bilist,
        bnumneigh,
        bfirstneigh,
        brcs,
        btypes,
        ntypes,
        type_map,
        umax_num_neigh_atoms,
        nghost,
        (CoordType)rmax_radial,
        (CoordType)rmax_angular,
        q_scaler,
        (CoordType)zbl_rmax,
        (CoordType)zbl_typewise_factor,
        zbl_cks,
        zbl_dks);

    return {betot_tensor, bforce_tensor, bvirial_tensor};
}


template <typename CoordType>
static std::vector<at::Tensor> nep_to_ef_rt_impl(
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    const at::Tensor& coeffs_tensor,
    const at::Tensor& w0_tensor,
    const at::Tensor& b0_tensor,
    const at::Tensor& w1_tensor,
    const at::Tensor& type_bias_tensor,
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& type_map_tensor,
    int nghost,
    double rmax_radial,
    double rmax_angular,
    const at::Tensor& q_scaler_tensor,
    double zbl_rmax,
    double zbl_typewise_factor,
    const at::Tensor& zbl_cks_tensor,
    const at::Tensor& zbl_dks_tensor)
{
    const int batch_size = (int)binum_tensor.size(0);
    const int natoms_pad = (int)bnumneigh_tensor.size(1);
    const int umax_num_neigh_atoms = (int)bfirstneigh_tensor.size(2);
    const int ntypes = (int)type_map_tensor.size(0);
    const int num_neurons = (int)(w1_tensor.size(0) / ntypes);

    at::TensorOptions float_options = brcs_tensor.options();

    at::Tensor betot_tensor = at::zeros({batch_size}, float_options);
    at::Tensor bforce_tensor = at::zeros({batch_size, natoms_pad + nghost, 3}, float_options);

    CoordType* betot = betot_tensor.data_ptr<CoordType>();
    CoordType (*bforce)[3] = (CoordType (*)[3])bforce_tensor.data_ptr<CoordType>();
    CoordType* coeffs = coeffs_tensor.data_ptr<CoordType>();
    CoordType* w0 = w0_tensor.data_ptr<CoordType>();
    CoordType* b0 = b0_tensor.data_ptr<CoordType>();
    CoordType* w1 = w1_tensor.data_ptr<CoordType>();
    CoordType* type_bias = type_bias_tensor.data_ptr<CoordType>();
    CoordType (*brcs)[3] = (CoordType (*)[3])brcs_tensor.data_ptr<CoordType>();
    CoordType* q_scaler = q_scaler_tensor.data_ptr<CoordType>();
    CoordType* zbl_cks = zbl_cks_tensor.data_ptr<CoordType>();
    CoordType* zbl_dks = zbl_dks_tensor.data_ptr<CoordType>();

    int* binum = binum_tensor.data_ptr<int>();
    int* bilist = bilist_tensor.data_ptr<int>();
    int* bnumneigh = bnumneigh_tensor.data_ptr<int>();
    int* bfirstneigh = bfirstneigh_tensor.data_ptr<int>();
    int* btypes = btypes_tensor.data_ptr<int>();
    int* type_map = type_map_tensor.data_ptr<int>();

    find_ef_nep_rt_torch_launcher<CoordType>(
        betot,
        bforce,
        chebyshev_size,
        n_radial_basis,
        n_angular_basis,
        l_max,
        num_neurons,
        coeffs,
        w0,
        b0,
        w1,
        type_bias,
        batch_size,
        natoms_pad,
        binum,
        bilist,
        bnumneigh,
        bfirstneigh,
        brcs,
        btypes,
        ntypes,
        type_map,
        umax_num_neigh_atoms,
        nghost,
        (CoordType)rmax_radial,
        (CoordType)rmax_angular,
        q_scaler,
        (CoordType)zbl_rmax,
        (CoordType)zbl_typewise_factor,
        zbl_cks,
        zbl_dks);

    return {betot_tensor, bforce_tensor};
}


std::vector<at::Tensor> NepToEFVOpCUDA_RT(
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    const at::Tensor& coeffs_tensor,
    const at::Tensor& w0_tensor,
    const at::Tensor& b0_tensor,
    const at::Tensor& w1_tensor,
    const at::Tensor& type_bias_tensor,
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& type_map_tensor,
    int nghost,
    double rmax_radial,
    double rmax_angular,
    const at::Tensor& q_scaler_tensor,
    double zbl_rmax,
    double zbl_typewise_factor,
    const at::Tensor& zbl_cks_tensor,
    const at::Tensor& zbl_dks_tensor)
{
    TORCH_CHECK(chebyshev_size > 0 && chebyshev_size <= 20,
                "nep_rt: chebyshev_size must be in [1, 20].");
    TORCH_CHECK(n_radial_basis >= 0 && n_radial_basis <= 20,
                "nep_rt: n_radial_basis must be in [0, 20].");
    TORCH_CHECK(n_angular_basis >= 0 && n_angular_basis <= 12,
                "nep_rt: n_angular_basis must be in [0, 12].");
    TORCH_CHECK(l_max >= 0 && l_max <= 4,
                "nep_rt: l_max must be in [0, 4].");
    check_rt_inputs(coeffs_tensor,
                    w0_tensor,
                    b0_tensor,
                    w1_tensor,
                    type_bias_tensor,
                    binum_tensor,
                    bilist_tensor,
                    bnumneigh_tensor,
                    bfirstneigh_tensor,
                    brcs_tensor,
                    btypes_tensor,
                    type_map_tensor,
                    q_scaler_tensor);

    if (brcs_tensor.scalar_type() == at::kFloat) {
        return nep_to_efv_rt_impl<float>(
            chebyshev_size, n_radial_basis, n_angular_basis, l_max,
            coeffs_tensor, w0_tensor, b0_tensor, w1_tensor, type_bias_tensor,
            binum_tensor, bilist_tensor, bnumneigh_tensor, bfirstneigh_tensor,
            brcs_tensor, btypes_tensor, type_map_tensor,
            nghost, rmax_radial, rmax_angular, q_scaler_tensor,
            zbl_rmax, zbl_typewise_factor, zbl_cks_tensor, zbl_dks_tensor);
    }

    return nep_to_efv_rt_impl<double>(
        chebyshev_size, n_radial_basis, n_angular_basis, l_max,
        coeffs_tensor, w0_tensor, b0_tensor, w1_tensor, type_bias_tensor,
        binum_tensor, bilist_tensor, bnumneigh_tensor, bfirstneigh_tensor,
        brcs_tensor, btypes_tensor, type_map_tensor,
        nghost, rmax_radial, rmax_angular, q_scaler_tensor,
        zbl_rmax, zbl_typewise_factor, zbl_cks_tensor, zbl_dks_tensor);
}


std::vector<at::Tensor> NepToEFOpCUDA_RT(
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    const at::Tensor& coeffs_tensor,
    const at::Tensor& w0_tensor,
    const at::Tensor& b0_tensor,
    const at::Tensor& w1_tensor,
    const at::Tensor& type_bias_tensor,
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& type_map_tensor,
    int nghost,
    double rmax_radial,
    double rmax_angular,
    const at::Tensor& q_scaler_tensor,
    double zbl_rmax,
    double zbl_typewise_factor,
    const at::Tensor& zbl_cks_tensor,
    const at::Tensor& zbl_dks_tensor)
{
    TORCH_CHECK(chebyshev_size > 0 && chebyshev_size <= 20,
                "nep_rt: chebyshev_size must be in [1, 20].");
    TORCH_CHECK(n_radial_basis >= 0 && n_radial_basis <= 20,
                "nep_rt: n_radial_basis must be in [0, 20].");
    TORCH_CHECK(n_angular_basis >= 0 && n_angular_basis <= 12,
                "nep_rt: n_angular_basis must be in [0, 12].");
    TORCH_CHECK(l_max >= 0 && l_max <= 4,
                "nep_rt: l_max must be in [0, 4].");
    check_rt_inputs(coeffs_tensor,
                    w0_tensor,
                    b0_tensor,
                    w1_tensor,
                    type_bias_tensor,
                    binum_tensor,
                    bilist_tensor,
                    bnumneigh_tensor,
                    bfirstneigh_tensor,
                    brcs_tensor,
                    btypes_tensor,
                    type_map_tensor,
                    q_scaler_tensor);

    if (brcs_tensor.scalar_type() == at::kFloat) {
        return nep_to_ef_rt_impl<float>(
            chebyshev_size, n_radial_basis, n_angular_basis, l_max,
            coeffs_tensor, w0_tensor, b0_tensor, w1_tensor, type_bias_tensor,
            binum_tensor, bilist_tensor, bnumneigh_tensor, bfirstneigh_tensor,
            brcs_tensor, btypes_tensor, type_map_tensor,
            nghost, rmax_radial, rmax_angular, q_scaler_tensor,
            zbl_rmax, zbl_typewise_factor, zbl_cks_tensor, zbl_dks_tensor);
    }

    return nep_to_ef_rt_impl<double>(
        chebyshev_size, n_radial_basis, n_angular_basis, l_max,
        coeffs_tensor, w0_tensor, b0_tensor, w1_tensor, type_bias_tensor,
        binum_tensor, bilist_tensor, bnumneigh_tensor, bfirstneigh_tensor,
        brcs_tensor, btypes_tensor, type_map_tensor,
        nghost, rmax_radial, rmax_angular, q_scaler_tensor,
        zbl_rmax, zbl_typewise_factor, zbl_cks_tensor, zbl_dks_tensor);
}


};  // namespace : nep_rt
};  // namespace : ai2pot
