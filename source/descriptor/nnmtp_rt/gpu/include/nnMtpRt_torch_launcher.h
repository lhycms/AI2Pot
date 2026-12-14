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

#ifndef AI2POT_NNMTP_RT_TORCH_LAUNCHER_H
#define AI2POT_NNMTP_RT_TORCH_LAUNCHER_H


namespace ai2pot {
namespace nnmtp_rt {


template <typename CoordType>
void find_efv_nnmtp_rt_torch_launcher(
    CoordType *d_betot_ptr,
    CoordType (*d_bforce)[3],
    CoordType *d_bvirial,
    int chebyshev_size,
    const CoordType *d_coeffs,
    const CoordType *d_w0,
    const CoordType *d_b0,
    const CoordType *d_w1,
    const CoordType *d_type_bias,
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
    const CoordType (*d_brcs)[3],
    int *d_btypes,
    int ntypes,
    int *d_type_map,
    int umax_num_neigh_atoms,
    int nghost,
    CoordType rmax,
    CoordType rmin,
    const CoordType *d_q_scaler,
    CoordType zbl_rmax,
    CoordType zbl_typewise_factor,
    const CoordType *d_zbl_cks,
    const CoordType *d_zbl_dks,
    int *d_schedule);


template <typename CoordType>
void find_ef_nnmtp_rt_torch_launcher(
    CoordType *d_betot_ptr,
    CoordType (*d_bforce)[3],
    int chebyshev_size,
    const CoordType *d_coeffs,
    const CoordType *d_w0,
    const CoordType *d_b0,
    const CoordType *d_w1,
    const CoordType *d_type_bias,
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
    const CoordType (*d_brcs)[3],
    int *d_btypes,
    int ntypes,
    int *d_type_map,
    int umax_num_neigh_atoms,
    int nghost,
    CoordType rmax,
    CoordType rmin,
    const CoordType *d_q_scaler,
    CoordType zbl_rmax,
    CoordType zbl_typewise_factor,
    const CoordType *d_zbl_cks,
    const CoordType *d_zbl_dks,
    int *d_schedule);


};  // namespace : nnmtp_rt
};  // namespace : ai2pot

#endif
