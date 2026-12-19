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

    You should have received a copy of the GNU Lesser General Public
    License along with AI2Pot. If not, see <https://www.gnu.org/licenses/>.
*/

#ifndef AI2POT_RT_LMP_KERNELS_H
#define AI2POT_RT_LMP_KERNELS_H

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Rebuild the model rows and scaled displacements from current positions.
 * Only entries below d_numneigh[center] are valid. The candidate list
 * remains intact until the next LAMMPS neighbour rebuild.
 */
void ai2pot_rt_compact_rcs_launcher(float *d_rcs,
                                    int *d_numneigh,
                                    int *d_firstneigh,
                                    const double *d_x,
                                    const int *d_ilist,
                                    const int *d_candidate_counts,
                                    const int *d_candidate_indices,
                                    int nlocal,
                                    int umax,
                                    float conv_length,
                                    float cutoff_norm,
                                    cudaStream_t stream);

/*
 * Copy the complete Kokkos list (including skin) into padded candidate rows.
 * Put the closest 48 first to favour the model's shared-memory cache.
 * Both strides are in elements. Output rows are indexed by ilist[ii].
 */
void ai2pot_rt_pack_candidates_launcher(int *d_bilist,
                                        int *d_bnumneigh,
                                        int *d_bfirstneigh,
                                        const int *d_ilist,
                                        const int *d_numneigh,
                                        const int *d_neighbors,
                                        int atom_stride,
                                        int neigh_stride,
                                        const double *d_x,
                                        int nlocal,
                                        int umax,
                                        int neighmask,
                                        cudaStream_t stream);

/*
 * Map LAMMPS 1-based atom types to model type indices for all local+ghost
 * atoms:   d_btypes[i] = d_lmp2model[d_types[i]]
 */
void ai2pot_rt_build_types_launcher(int *d_btypes,
                                    const int *d_types,
                                    const int *d_lmp2model,
                                    int nall,
                                    cudaStream_t stream);

/*
 * Accumulate model forces (float) into the LAMMPS force array (double):
 *   d_f[i] += d_df[i] * scale
 */
void ai2pot_rt_add_force_launcher(double *d_f,
                                  const float *d_df,
                                  long long n3,
                                  double scale,
                                  cudaStream_t stream);

/*
 * Kokkos clears only local forces with newton off; zero the ghost force
 * accumulators before adding new neighbour contributions.
 */
void ai2pot_rt_zero_ghost_force_launcher(double *d_f,
                                         int nlocal,
                                         int nall,
                                         cudaStream_t stream);

/*
 * Kokkos runs with newton off, so ghost forces are not returned to their
 * owners by LAMMPS. Fold ghost forces into local owners using the precomputed
 * ghost_owner map (owner < 0 entries are skipped).
 */
void ai2pot_rt_reduce_ghost_force_launcher(double *d_f,
                                           const int *d_ghost_owner,
                                           int nlocal,
                                           int nall,
                                           cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
