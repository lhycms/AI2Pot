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

#ifndef AI2POT_RT_LMP_API_H
#define AI2POT_RT_LMP_API_H

/*
 * Interface copy of source/descriptor/mtpr_rt/lammps/ai2pot_rt_lmp_api.h.
 * Keep the two in sync when the C API changes.
 *
 * Torch-free C API for the ai2pot_rt/kk (Kokkos) LAMMPS pair.
 *
 * The implementation lives in libai2pot_rt_lammps.so, which embeds libtorch,
 * the mtpr_rt CUDA operator and a device-side neighbor/position assembler.
 * Keeping torch out of the LAMMPS translation units avoids ABI/header coupling.
 */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AI2PotRTEngine AI2PotRTEngine;

AI2PotRTEngine *ai2pot_rt_engine_create(const char *pt_path,
                                        int device_index,
                                        char *errbuf,
                                        int errlen);

void ai2pot_rt_engine_destroy(AI2PotRTEngine *engine);

const char *ai2pot_rt_engine_potential_type(const AI2PotRTEngine *engine);
const char *ai2pot_rt_engine_device_str(const AI2PotRTEngine *engine);
const char *ai2pot_rt_engine_last_error(const AI2PotRTEngine *engine);

/* Model metadata (host copies). */
const int *ai2pot_rt_engine_type_map(const AI2PotRTEngine *engine);
int ai2pot_rt_engine_ntypes(const AI2PotRTEngine *engine);
int ai2pot_rt_engine_umax_num_neigh_atoms(const AI2PotRTEngine *engine);
double ai2pot_rt_engine_cutoff(const AI2PotRTEngine *engine);
int ai2pot_rt_engine_fit_virial(const AI2PotRTEngine *engine);

/*
 * Device-resident interface (Kokkos pair).
 *
 * pack_neighbors_device consumes a CSR list (e.g. NeighListKokkos):
 * d_ilist/d_numneigh have inum entries; d_neighbors[(ii * atom_stride) +
 * j * neigh_stride] is the j-th neighbour of ilist[ii] (both strides in
 * elements, so any Kokkos layout works); d_types holds 1-based LAMMPS types
 * for all nlocal+nghost atoms, d_tag their atom tags (used to map ghost
 * images back to local owners) and d_x is the device position array
 * (nlocal+nghost)*3 doubles. Called only when the neighbour list is rebuilt.
 *
 * reduce_ghosts: 1 = build the atom-tag ghost owner map and fold ghost forces
 * on the device (single MPI rank); 0 = skip it and let the pair return ghost
 * forces with LAMMPS' standard reverse communication (multi-rank).
 */
int ai2pot_rt_engine_pack_neighbors_device(AI2PotRTEngine *engine,
                                           int nlocal,
                                           int nghost,
                                           const int *d_ilist,
                                           const int *d_numneigh,
                                           const int *d_neighbors,
                                           int atom_stride,
                                           int neigh_stride,
                                           const double *d_x,
                                           const int *d_types,
                                           const int *d_tag,
                                           int lammps_ntypes,
                                           const int *lmp2model_index,
                                           int neighmask,
                                           int reduce_ghosts);

/*
 * Run inference with device-resident positions/forces. Adds inv_conv_force *
 * model force into d_f (double, all nlocal+nghost atoms) and returns the
 * energy (eV) and virial (LAMMPS order xx,yy,zz,xy,xz,yz) as host scalars.
 */
int ai2pot_rt_engine_compute_device(AI2PotRTEngine *engine,
                                    const double *d_x,
                                    double *d_f,
                                    int nlocal,
                                    int nghost,
                                    int eflag_global,
                                    int vflag_global,
                                    double *energy_out,
                                    double *virial6_out,
                                    int reduce_ghosts);

#ifdef __cplusplus
}
#endif

#endif
