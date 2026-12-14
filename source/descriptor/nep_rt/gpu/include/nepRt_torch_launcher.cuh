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

#ifndef AI2POT_NEP_RT_TORCH_LAUNCHER_CUH
#define AI2POT_NEP_RT_TORCH_LAUNCHER_CUH
#include "./nepRt_torch_launcher.h"
#include "../../include/nepRt_kernels.cuh"


namespace ai2pot {
namespace nep_rt {


static inline
size_t rt_shared_bytes(int n_radial_basis,
                       int n_angular_basis,
                       int l_max,
                       int num_neurons,
                       int nwarps,
                       int cache_neighbors,
                       size_t sizeof_coord,
                       int with_virial)
{
    int nB = l_max * l_max + 2 * l_max;
    size_t num_desc = (size_t)n_radial_basis + (size_t)n_angular_basis * l_max;
    size_t num_S = (size_t)n_angular_basis * nB;
    size_t cache_floats = (size_t)cache_neighbors
                          * (2 * (size_t)n_radial_basis
                             + 2 * (size_t)n_angular_basis
                             + (size_t)nB
                             + (size_t)(l_max + 1)
                             + 3
                             + 1);
    size_t num_T = 2 * num_desc
                   + 2 * num_S
                   + (size_t)nwarps * RT_CHEB_SLOTS
                   + cache_floats
                   + (size_t)nwarps
                   + 2 * (size_t)num_neurons
                   + 3
                   + (with_virial ? 9 : 0);

    return num_T * sizeof_coord;
}


template <typename CoordType, bool WITH_VIRIAL, int CHEB_SIZE>
static __host__
void rt_launch_impl(
    CoordType *d_betot_ptr,
    CoordType (*d_bforce)[3],
    CoordType *d_bvirial,
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const CoordType *d_coeffs,
    const CoordType *d_w0,
    const CoordType *d_b0,
    const CoordType *d_w1,
    const CoordType *d_type_bias,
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
    CoordType rmax_radial,
    CoordType rmax_angular,
    const CoordType *d_q_scaler,
    CoordType zbl_rmax,
    CoordType zbl_typewise_factor,
    const CoordType *d_zbl_cks,
    const CoordType *d_zbl_dks)
{
    if ((batch_size <= 0) || (natoms_pad <= 0))
        return;

    const int block_size = RT_BLOCK_SIZE;
    const int nwarps = block_size / 32;
    const int cache_neighbors = min(umax_num_neigh_atoms, RT_CACHE_NEIGHBORS);

    const size_t smem_bytes = rt_shared_bytes(n_radial_basis,
                                              n_angular_basis,
                                              l_max,
                                              num_neurons,
                                              nwarps,
                                              cache_neighbors,
                                              sizeof(CoordType),
                                              WITH_VIRIAL ? 1 : 0);

    dim3 grid_size(natoms_pad, batch_size);
    dim3 block(block_size);

    find_efv_nep_rt_kernel<CoordType, WITH_VIRIAL, CHEB_SIZE><<<grid_size, block, smem_bytes>>>(
        d_betot_ptr,
        d_bforce,
        d_bvirial,
        chebyshev_size,
        n_radial_basis,
        n_angular_basis,
        l_max,
        num_neurons,
        d_coeffs,
        d_w0,
        d_b0,
        d_w1,
        d_type_bias,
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
        rmax_radial,
        rmax_angular,
        d_q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        d_zbl_cks,
        d_zbl_dks);
}


template <typename CoordType>
__host__
void find_efv_nep_rt_torch_launcher(
    CoordType *d_betot_ptr,
    CoordType (*d_bforce)[3],
    CoordType *d_bvirial,
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const CoordType *d_coeffs,
    const CoordType *d_w0,
    const CoordType *d_b0,
    const CoordType *d_w1,
    const CoordType *d_type_bias,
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
    CoordType rmax_radial,
    CoordType rmax_angular,
    const CoordType *d_q_scaler,
    CoordType zbl_rmax,
    CoordType zbl_typewise_factor,
    const CoordType *d_zbl_cks,
    const CoordType *d_zbl_dks)
{
    (chebyshev_size == 8)
        ? rt_launch_impl<CoordType, true, 8>(
        d_betot_ptr, d_bforce, d_bvirial,
        chebyshev_size, n_radial_basis, n_angular_basis, l_max, num_neurons,
        d_coeffs, d_w0, d_b0, d_w1, d_type_bias,
        batch_size, natoms_pad,
        d_binum, d_bilist, d_bnumneigh, d_bfirstneigh, d_brcs, d_btypes,
        ntypes, d_type_map, umax_num_neigh_atoms, nghost,
        rmax_radial, rmax_angular, d_q_scaler,
        zbl_rmax, zbl_typewise_factor, d_zbl_cks, d_zbl_dks)
        : rt_launch_impl<CoordType, true, 0>(
        d_betot_ptr, d_bforce, d_bvirial,
        chebyshev_size, n_radial_basis, n_angular_basis, l_max, num_neurons,
        d_coeffs, d_w0, d_b0, d_w1, d_type_bias,
        batch_size, natoms_pad,
        d_binum, d_bilist, d_bnumneigh, d_bfirstneigh, d_brcs, d_btypes,
        ntypes, d_type_map, umax_num_neigh_atoms, nghost,
        rmax_radial, rmax_angular, d_q_scaler,
        zbl_rmax, zbl_typewise_factor, d_zbl_cks, d_zbl_dks);
}


template <typename CoordType>
__host__
void find_ef_nep_rt_torch_launcher(
    CoordType *d_betot_ptr,
    CoordType (*d_bforce)[3],
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const CoordType *d_coeffs,
    const CoordType *d_w0,
    const CoordType *d_b0,
    const CoordType *d_w1,
    const CoordType *d_type_bias,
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
    CoordType rmax_radial,
    CoordType rmax_angular,
    const CoordType *d_q_scaler,
    CoordType zbl_rmax,
    CoordType zbl_typewise_factor,
    const CoordType *d_zbl_cks,
    const CoordType *d_zbl_dks)
{
    (chebyshev_size == 8)
        ? rt_launch_impl<CoordType, false, 8>(
        d_betot_ptr, d_bforce, nullptr,
        chebyshev_size, n_radial_basis, n_angular_basis, l_max, num_neurons,
        d_coeffs, d_w0, d_b0, d_w1, d_type_bias,
        batch_size, natoms_pad,
        d_binum, d_bilist, d_bnumneigh, d_bfirstneigh, d_brcs, d_btypes,
        ntypes, d_type_map, umax_num_neigh_atoms, nghost,
        rmax_radial, rmax_angular, d_q_scaler,
        zbl_rmax, zbl_typewise_factor, d_zbl_cks, d_zbl_dks)
        : rt_launch_impl<CoordType, false, 0>(
        d_betot_ptr, d_bforce, nullptr,
        chebyshev_size, n_radial_basis, n_angular_basis, l_max, num_neurons,
        d_coeffs, d_w0, d_b0, d_w1, d_type_bias,
        batch_size, natoms_pad,
        d_binum, d_bilist, d_bnumneigh, d_bfirstneigh, d_brcs, d_btypes,
        ntypes, d_type_map, umax_num_neigh_atoms, nghost,
        rmax_radial, rmax_angular, d_q_scaler,
        zbl_rmax, zbl_typewise_factor, d_zbl_cks, d_zbl_dks);
}


};  // namespace : nep_rt
};  // namespace : ai2pot

#endif
