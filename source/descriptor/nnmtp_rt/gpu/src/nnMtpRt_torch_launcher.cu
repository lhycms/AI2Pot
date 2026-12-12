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

#include "../include/nnMtpRt_torch_launcher.cuh"


// 1. find_efv_nnmtp_rt
template void ai2pot::nnmtp_rt::find_efv_nnmtp_rt_torch_launcher<float>(
    float *d_betot_ptr,
    float (*d_bforce)[3],
    float *d_bvirial,
    int chebyshev_size,
    const float *d_coeffs,
    const float *d_w0,
    const float *d_b0,
    const float *d_w1,
    const float *d_type_bias,
    int num_neurons,
    const int alpha_moments_count,
    const int alpha_index_basic_count,
    const int (*d_alpha_index_basic)[4],
    const int alpha_index_times_count,
    const int (*d_alpha_index_times)[4],
    const int alpha_scalar_moments,
    const int *d_alpha_moment_mapping,
    int nmus,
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
    float rmax,
    float rmin,
    const float *d_q_scaler,
    float zbl_rmax,
    float zbl_typewise_factor,
    const float *d_zbl_cks,
    const float *d_zbl_dks,
    int *d_schedule);


template void ai2pot::nnmtp_rt::find_efv_nnmtp_rt_torch_launcher<double>(
    double *d_betot_ptr,
    double (*d_bforce)[3],
    double *d_bvirial,
    int chebyshev_size,
    const double *d_coeffs,
    const double *d_w0,
    const double *d_b0,
    const double *d_w1,
    const double *d_type_bias,
    int num_neurons,
    const int alpha_moments_count,
    const int alpha_index_basic_count,
    const int (*d_alpha_index_basic)[4],
    const int alpha_index_times_count,
    const int (*d_alpha_index_times)[4],
    const int alpha_scalar_moments,
    const int *d_alpha_moment_mapping,
    int nmus,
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
    double rmax,
    double rmin,
    const double *d_q_scaler,
    double zbl_rmax,
    double zbl_typewise_factor,
    const double *d_zbl_cks,
    const double *d_zbl_dks,
    int *d_schedule);


// 2. find_ef_nnmtp_rt
template void ai2pot::nnmtp_rt::find_ef_nnmtp_rt_torch_launcher<float>(
    float *d_betot_ptr,
    float (*d_bforce)[3],
    int chebyshev_size,
    const float *d_coeffs,
    const float *d_w0,
    const float *d_b0,
    const float *d_w1,
    const float *d_type_bias,
    int num_neurons,
    const int alpha_moments_count,
    const int alpha_index_basic_count,
    const int (*d_alpha_index_basic)[4],
    const int alpha_index_times_count,
    const int (*d_alpha_index_times)[4],
    const int alpha_scalar_moments,
    const int *d_alpha_moment_mapping,
    int nmus,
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
    float rmax,
    float rmin,
    const float *d_q_scaler,
    float zbl_rmax,
    float zbl_typewise_factor,
    const float *d_zbl_cks,
    const float *d_zbl_dks,
    int *d_schedule);


template void ai2pot::nnmtp_rt::find_ef_nnmtp_rt_torch_launcher<double>(
    double *d_betot_ptr,
    double (*d_bforce)[3],
    int chebyshev_size,
    const double *d_coeffs,
    const double *d_w0,
    const double *d_b0,
    const double *d_w1,
    const double *d_type_bias,
    int num_neurons,
    const int alpha_moments_count,
    const int alpha_index_basic_count,
    const int (*d_alpha_index_basic)[4],
    const int alpha_index_times_count,
    const int (*d_alpha_index_times)[4],
    const int alpha_scalar_moments,
    const int *d_alpha_moment_mapping,
    int nmus,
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
    double rmax,
    double rmin,
    const double *d_q_scaler,
    double zbl_rmax,
    double zbl_typewise_factor,
    const double *d_zbl_cks,
    const double *d_zbl_dks,
    int *d_schedule);
