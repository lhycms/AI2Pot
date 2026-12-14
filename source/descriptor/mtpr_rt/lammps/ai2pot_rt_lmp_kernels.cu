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

#include "ai2pot_rt_lmp_kernels.h"


// Keep the K nearest neighbours of each atom at the front of the padded row,
// matching the neighbour-cache capacity of the mtpr_rt kernel (48).
#define AI2POT_RT_PACK_CACHE 48


__global__ void ai2pot_rt_pack_neighbors_kernel(int *bilist,
                                                int *bnumneigh,
                                                int *bfirstneigh,
                                                const int *ilist,
                                                const int *numneigh,
                                                const int *neighbors,
                                                int atom_stride,
                                                int neigh_stride,
                                                const double *x,
                                                int nlocal,
                                                int umax,
                                                int neighmask,
                                                double rcut2)
{
    const int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= nlocal)
        return;

    const int center = ilist[ii];
    const int num = numneigh[ii];
    bilist[ii] = center;

    int keep = num < umax ? num : umax;
    if (keep > AI2POT_RT_PACK_CACHE)
        keep = AI2POT_RT_PACK_CACHE;

    float dist[AI2POT_RT_PACK_CACHE];
    int sel[AI2POT_RT_PACK_CACHE];
    int count = 0;

    const double *xc = x + (long long)center * 3;
    const int *row = neighbors + (long long)ii * atom_stride;
    const long long jstride = neigh_stride;

    for (int j=0; j<num; j++) {
        const int neighbor = row[(long long)j * jstride] & neighmask;
        const double *xn = x + (long long)neighbor * 3;
        const double dx = xn[0] - xc[0];
        const double dy = xn[1] - xc[1];
        const double dz = xn[2] - xc[2];
        const double d2d = dx*dx + dy*dy + dz*dz;

        // The model never reads neighbours beyond its cutoff; drop them so
        // the per-step kernels iterate only over contributing neighbours.
        if (d2d > rcut2)
            continue;

        const float d2 = (float)d2d;
        int pos;
        if (count >= keep) {
            if (d2 >= dist[keep-1])
                continue;
            pos = keep - 1;
        } else {
            pos = count;
            count++;
        }

        while (pos > 0 && dist[pos-1] > d2) {
            dist[pos] = dist[pos-1];
            sel[pos] = sel[pos-1];
            pos--;
        }
        dist[pos] = d2;
        sel[pos] = j;
    }

    int out = 0;
    for (int k=0; k<count; k++)
        bfirstneigh[(long long)center * umax + (out++)] =
            row[(long long)sel[k] * jstride] & neighmask;

    // Remaining in-cutoff neighbours in LAMMPS order; selected ones excluded.
    for (int j=0; j<num && out<umax; j++) {
        const int neighbor = row[(long long)j * jstride] & neighmask;
        const double *xn = x + (long long)neighbor * 3;
        const double dx = xn[0] - xc[0];
        const double dy = xn[1] - xc[1];
        const double dz = xn[2] - xc[2];
        if (dx*dx + dy*dy + dz*dz > rcut2)
            continue;

        bool chosen = false;
        for (int k=0; k<count; k++) {
            if (sel[k] == j) {
                chosen = true;
                break;
            }
        }
        if (!chosen)
            bfirstneigh[(long long)center * umax + (out++)] = neighbor;
    }

    bnumneigh[center] = out;
    for (int j=out; j<umax; j++)
        bfirstneigh[(long long)center * umax + j] = 0;
}


__global__ void ai2pot_rt_build_types_kernel(int *btypes,
                                             const int *types,
                                             const int *lmp2model,
                                             int nall)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nall)
        btypes[i] = lmp2model[types[i]];
}


// Kokkos clears only nlocal forces when newton is off; ghost accumulators
// must be reset before the pair adds new neighbour contributions.
__global__ void ai2pot_rt_zero_ghost_force_kernel(double *f, int nlocal, int nall)
{
    const int g = nlocal + blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nall)
        return;
    f[(long long)g * 3 + 0] = 0.0;
    f[(long long)g * 3 + 1] = 0.0;
    f[(long long)g * 3 + 2] = 0.0;
}


__global__ void ai2pot_rt_add_force_kernel(double *f,
                                           const float *df,
                                           long long n3,
                                           double scale)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n3)
        f[i] += (double)df[i] * scale;
}


// Kokkos runs with newton off, so LAMMPS does not return ghost forces to
// their owners. The MTP kernel sends cross terms to neighbors, including
// periodic images; fold those ghost forces back into the local owners.
__global__ void ai2pot_rt_reduce_ghost_force_kernel(double *f,
                                                    const int *ghost_owner,
                                                    int nlocal,
                                                    int nall)
{
    const int g = nlocal + blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nall)
        return;
    const int owner = ghost_owner[g];
    if (owner < 0)
        return;
    // Several periodic images can map to the same owner.
    atomicAdd(&f[(long long)owner * 3 + 0], f[(long long)g * 3 + 0]);
    atomicAdd(&f[(long long)owner * 3 + 1], f[(long long)g * 3 + 1]);
    atomicAdd(&f[(long long)owner * 3 + 2], f[(long long)g * 3 + 2]);
}


__global__ void ai2pot_rt_build_rcs_kernel(float *rcs,
                                          const double *x,
                                          const int *ilist,
                                          const int *numneigh,
                                          const int *firstneigh,
                                          int nlocal,
                                          int umax,
                                          float conv_length)
{
    const int ii = blockIdx.x;
    if (ii >= nlocal)
        return;

    const int center = ilist[ii];
    const int num = numneigh[center];
    const double *x_center = x + (long long)center * 3;

    for (int j=threadIdx.x; j<num; j+=blockDim.x) {
        const int neighbor = firstneigh[(long long)center * umax + j];
        const double *x_neighbor = x + (long long)neighbor * 3;
        float *out = rcs + ((long long)center * umax + j) * 3;
        out[0] = (float)(x_neighbor[0] - x_center[0]) * conv_length;
        out[1] = (float)(x_neighbor[1] - x_center[1]) * conv_length;
        out[2] = (float)(x_neighbor[2] - x_center[2]) * conv_length;
    }
}


void ai2pot_rt_build_rcs_launcher(float *d_rcs,
                                  const double *d_x,
                                  const int *d_ilist,
                                  const int *d_numneigh,
                                  const int *d_firstneigh,
                                  int nlocal,
                                  int umax,
                                  float conv_length,
                                  cudaStream_t stream)
{
    if (nlocal <= 0)
        return;

    const int threads = 128;
    ai2pot_rt_build_rcs_kernel<<<nlocal, threads, 0, stream>>>(
        d_rcs,
        d_x,
        d_ilist,
        d_numneigh,
        d_firstneigh,
        nlocal,
        umax,
        conv_length);
}


void ai2pot_rt_pack_neighbors_launcher(int *d_bilist,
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
                                       double rcut2,
                                       cudaStream_t stream)
{
    if (nlocal <= 0)
        return;

    const int threads = 128;
    const int blocks = (nlocal + threads - 1) / threads;
    ai2pot_rt_pack_neighbors_kernel<<<blocks, threads, 0, stream>>>(
        d_bilist,
        d_bnumneigh,
        d_bfirstneigh,
        d_ilist,
        d_numneigh,
        d_neighbors,
        atom_stride,
        neigh_stride,
        d_x,
        nlocal,
        umax,
        neighmask,
        rcut2);
}


void ai2pot_rt_build_types_launcher(int *d_btypes,
                                    const int *d_types,
                                    const int *d_lmp2model,
                                    int nall,
                                    cudaStream_t stream)
{
    if (nall <= 0)
        return;

    const int threads = 128;
    const int blocks = (nall + threads - 1) / threads;
    ai2pot_rt_build_types_kernel<<<blocks, threads, 0, stream>>>(
        d_btypes, d_types, d_lmp2model, nall);
}


void ai2pot_rt_add_force_launcher(double *d_f,
                                  const float *d_df,
                                  long long n3,
                                  double scale,
                                  cudaStream_t stream)
{
    if (n3 <= 0)
        return;

    const int threads = 256;
    const long long blocks = (n3 + threads - 1) / threads;
    ai2pot_rt_add_force_kernel<<<(int)blocks, threads, 0, stream>>>(
        d_f, d_df, n3, scale);
}


void ai2pot_rt_zero_ghost_force_launcher(double *d_f,
                                         int nlocal,
                                         int nall,
                                         cudaStream_t stream)
{
    if (nall <= nlocal)
        return;

    const int threads = 256;
    const int nghost = nall - nlocal;
    const int blocks = (nghost + threads - 1) / threads;
    ai2pot_rt_zero_ghost_force_kernel<<<blocks, threads, 0, stream>>>(
        d_f, nlocal, nall);
}


void ai2pot_rt_reduce_ghost_force_launcher(double *d_f,
                                           const int *d_ghost_owner,
                                           int nlocal,
                                           int nall,
                                           cudaStream_t stream)
{
    if (nall <= nlocal)
        return;

    const int threads = 256;
    const int nghost = nall - nlocal;
    const int blocks = (nghost + threads - 1) / threads;
    ai2pot_rt_reduce_ghost_force_kernel<<<blocks, threads, 0, stream>>>(
        d_f, d_ghost_owner, nlocal, nall);
}
