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

#ifndef AI2POT_NNMTP_RT_TORCH_LAUNCHER_CUH
#define AI2POT_NNMTP_RT_TORCH_LAUNCHER_CUH
#include "./nnMtpRt_torch_launcher.h"
#include "../../include/nnMtpRt_kernels.cuh"


namespace ai2pot {
namespace nnmtp_rt {


static inline
size_t rt_shared_bytes(int alpha_moments_count,
                       int alpha_index_basic_count,
                       int cache_neighbors,
                       int nwarps,
                       int nmus,
                       int num_neurons,
                       size_t sizeof_coord,
                       int with_virial)
{
    size_t mom_pad = ((size_t)2 * alpha_moments_count + 3) & ~(size_t)3;
    size_t num_T = mom_pad
                   + (size_t)cache_neighbors * RT_KMAX
                   + (size_t)cache_neighbors * RT_KMAX * 3
                   + (size_t)cache_neighbors * 3
                   + (size_t)cache_neighbors
                   + (size_t)cache_neighbors * nmus * 2
                   + (size_t)nwarps
                   + (size_t)num_neurons * 2
                   + 3
                   + (with_virial ? 9 : 0);
    size_t num_I = (size_t)cache_neighbors + (size_t)alpha_index_basic_count;

    return num_T * sizeof_coord + num_I * sizeof(int);
}


static inline
int rt_max_cache_neighbors(int alpha_moments_count,
                           int alpha_index_basic_count,
                           int umax_num_neigh_atoms,
                           int nwarps,
                           int nmus,
                           int num_neurons,
                           size_t sizeof_coord,
                           int with_virial)
{
    int device = 0;
    cudaGetDevice(&device);

    int optin_shared = 0;
    cudaDeviceGetAttribute(&optin_shared,
                           cudaDevAttrMaxSharedMemoryPerBlockOptin,
                           device);
    if (optin_shared <= 0)
        optin_shared = 48 * 1024;

    int cache_neighbors = min(umax_num_neigh_atoms, RT_CACHE_NEIGHBORS);
    while (cache_neighbors > 0) {
        size_t bytes = rt_shared_bytes(alpha_moments_count,
                                       alpha_index_basic_count,
                                       cache_neighbors,
                                       nwarps,
                                       nmus,
                                       num_neurons,
                                       sizeof_coord,
                                       with_virial);
        if (bytes <= (size_t)optin_shared)
            break;
        cache_neighbors--;
    }

    return cache_neighbors;
}


template <typename CoordType, bool WITH_VIRIAL, int CHEB_SIZE>
static __host__
void rt_launch_impl(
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
    int *d_schedule)
{
    if ((batch_size <= 0) || (natoms_pad <= 0))
        return;

    const int block_size = RT_BLOCK_SIZE;
    const int nwarps = block_size / 32;

    const int cache_neighbors = rt_max_cache_neighbors(alpha_moments_count,
                                                       alpha_index_basic_count,
                                                       umax_num_neigh_atoms,
                                                       nwarps,
                                                       nmus,
                                                       num_neurons,
                                                       sizeof(CoordType),
                                                       WITH_VIRIAL ? 1 : 0);
    const size_t smem_bytes = rt_shared_bytes(alpha_moments_count,
                                              alpha_index_basic_count,
                                              cache_neighbors,
                                              nwarps,
                                              nmus,
                                              num_neurons,
                                              sizeof(CoordType),
                                              WITH_VIRIAL ? 1 : 0);

    // 1. Build degree/power schedule and CSR (one block)
    const size_t schedule_smem = (size_t)(alpha_moments_count + block_size + 1)
                                 * sizeof(int);
    const bool compact = std::is_same<CoordType, float>::value
                         && alpha_moments_count >= 128 && alpha_moments_count <= 1024;
    mtp_schedule::build_schedule_rt_kernel<RT_POLY_DEGREE><<<1, block_size, schedule_smem>>>(
        compact,
        alpha_moments_count,
        alpha_index_basic_count,
        alpha_index_times_count,
        d_alpha_index_basic,
        d_alpha_index_times,
        d_schedule);

    // 2. Main kernel
    static bool smem_configured = false;
    if (!smem_configured) {
        cudaFuncSetAttribute(
            (const void*)find_efv_nnmtp_rt_kernel<CoordType, WITH_VIRIAL, CHEB_SIZE>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        if (smem_bytes > 48 * 1024) {
            cudaFuncSetAttribute(
                (const void*)find_efv_nnmtp_rt_kernel<CoordType, WITH_VIRIAL, CHEB_SIZE>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes);
        }
        smem_configured = true;
    }

    dim3 grid_size(natoms_pad, batch_size);
    dim3 block(block_size);

    find_efv_nnmtp_rt_kernel<CoordType, WITH_VIRIAL, CHEB_SIZE><<<grid_size, block, smem_bytes>>>(
        d_betot_ptr,
        d_bforce,
        d_bvirial,
        chebyshev_size,
        d_coeffs,
        d_w0,
        d_b0,
        d_w1,
        d_type_bias,
        num_neurons,
        alpha_moments_count,
        alpha_index_basic_count,
        d_alpha_index_basic,
        alpha_index_times_count,
        d_alpha_index_times,
        alpha_scalar_moments,
        d_alpha_moment_mapping,
        nmus,
        batch_size,
        natoms_pad,
        d_binum,
        d_bilist,
        d_bnumneigh,
        d_bfirstneigh,
        d_brcs,
        d_btypes,
        ntypes,
        d_type_map,
        umax_num_neigh_atoms,
        cache_neighbors,
        nghost,
        rmax,
        rmin,
        d_q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        d_zbl_cks,
        d_zbl_dks,
        d_schedule);
}


template <typename CoordType>
__host__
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
    int *d_schedule)
{
    (chebyshev_size == 8)
        ? rt_launch_impl<CoordType, true, 8>(
        d_betot_ptr,
        d_bforce,
        d_bvirial,
        chebyshev_size,
        d_coeffs,
        d_w0,
        d_b0,
        d_w1,
        d_type_bias,
        num_neurons,
        alpha_moments_count,
        alpha_index_basic_count,
        d_alpha_index_basic,
        alpha_index_times_count,
        d_alpha_index_times,
        alpha_scalar_moments,
        d_alpha_moment_mapping,
        nmus,
        batch_size,
        natoms_pad,
        d_binum,
        d_bilist,
        d_bnumneigh,
        d_bfirstneigh,
        d_brcs,
        d_btypes,
        ntypes,
        d_type_map,
        umax_num_neigh_atoms,
        nghost,
        rmax,
        rmin,
        d_q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        d_zbl_cks,
        d_zbl_dks,
        d_schedule)
        : rt_launch_impl<CoordType, true, 0>(
        d_betot_ptr,
        d_bforce,
        d_bvirial,
        chebyshev_size,
        d_coeffs,
        d_w0,
        d_b0,
        d_w1,
        d_type_bias,
        num_neurons,
        alpha_moments_count,
        alpha_index_basic_count,
        d_alpha_index_basic,
        alpha_index_times_count,
        d_alpha_index_times,
        alpha_scalar_moments,
        d_alpha_moment_mapping,
        nmus,
        batch_size,
        natoms_pad,
        d_binum,
        d_bilist,
        d_bnumneigh,
        d_bfirstneigh,
        d_brcs,
        d_btypes,
        ntypes,
        d_type_map,
        umax_num_neigh_atoms,
        nghost,
        rmax,
        rmin,
        d_q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        d_zbl_cks,
        d_zbl_dks,
        d_schedule);
}


template <typename CoordType>
__host__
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
    int *d_schedule)
{
    (chebyshev_size == 8)
        ? rt_launch_impl<CoordType, false, 8>(
        d_betot_ptr,
        d_bforce,
        nullptr,
        chebyshev_size,
        d_coeffs,
        d_w0,
        d_b0,
        d_w1,
        d_type_bias,
        num_neurons,
        alpha_moments_count,
        alpha_index_basic_count,
        d_alpha_index_basic,
        alpha_index_times_count,
        d_alpha_index_times,
        alpha_scalar_moments,
        d_alpha_moment_mapping,
        nmus,
        batch_size,
        natoms_pad,
        d_binum,
        d_bilist,
        d_bnumneigh,
        d_bfirstneigh,
        d_brcs,
        d_btypes,
        ntypes,
        d_type_map,
        umax_num_neigh_atoms,
        nghost,
        rmax,
        rmin,
        d_q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        d_zbl_cks,
        d_zbl_dks,
        d_schedule)
        : rt_launch_impl<CoordType, false, 0>(
        d_betot_ptr,
        d_bforce,
        nullptr,
        chebyshev_size,
        d_coeffs,
        d_w0,
        d_b0,
        d_w1,
        d_type_bias,
        num_neurons,
        alpha_moments_count,
        alpha_index_basic_count,
        d_alpha_index_basic,
        alpha_index_times_count,
        d_alpha_index_times,
        alpha_scalar_moments,
        d_alpha_moment_mapping,
        nmus,
        batch_size,
        natoms_pad,
        d_binum,
        d_bilist,
        d_bnumneigh,
        d_bfirstneigh,
        d_brcs,
        d_btypes,
        ntypes,
        d_type_map,
        umax_num_neigh_atoms,
        nghost,
        rmax,
        rmin,
        d_q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        d_zbl_cks,
        d_zbl_dks,
        d_schedule);
}


};  // namespace : nnmtp_rt
};  // namespace : ai2pot

#endif
