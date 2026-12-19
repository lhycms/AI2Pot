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

#ifndef AI2POT_NNMTP_RT_KERNELS_CUH
#define AI2POT_NNMTP_RT_KERNELS_CUH
#include <cuda_runtime.h>
#include "../../mtpr_rt/include/mtpSchedule.cuh"
#include <device_launch_parameters.h>
#include <math.h>
#include <stdio.h>
#include <type_traits>


namespace ai2pot {
namespace nnmtp_rt {

// 1. Compile-time limits (MAX_MTP_LEVEL <= 20 => max exponent sum = 8)
constexpr int RT_KMAX = 9;        // exponent powers 0 .. 8
constexpr int RT_MAX_CHEBYSHEV_SIZE = 20;
constexpr int RT_CACHE_NEIGHBORS = 40;
constexpr int RT_BLOCK_SIZE = 160;
constexpr int RT_MIN_BLOCKS = 9;
// Highest Cartesian degree in the specialized level-16 basis.
constexpr int RT_POLY_DEGREE = 6;

// Phase-disable macros are for profiling only; keep all phases enabled by default.
#ifndef RT_SKIP_ENERGY
#define RT_SKIP_ENERGY 0
#endif
#ifndef RT_SKIP_CHAIN
#define RT_SKIP_CHAIN 0
#endif
#ifndef RT_SKIP_FORCE
#define RT_SKIP_FORCE 0
#endif
#ifndef RT_SKIP_CACHE
#define RT_SKIP_CACHE 0
#endif
#ifndef RT_SKIP_INIT
#define RT_SKIP_INIT 0
#endif
#ifndef RT_SKIP_SEED
#define RT_SKIP_SEED 0
#endif
#ifndef RT_SKIP_FLUSH
#define RT_SKIP_FLUSH 0
#endif


template <typename CoordType>
static __device__ __forceinline__
void rt_find_switch_func(CoordType& val,
                         CoordType& der2r,
                         CoordType rmax,
                         CoordType rmin,
                         CoordType distance_ij)
{
    CoordType uu = (distance_ij - rmin) / (rmax - rmin);
    CoordType uu2 = uu * uu;

    if (distance_ij < rmin) {
        val = (CoordType)0.0;
        der2r = (CoordType)0.0;
    } else if (distance_ij <= rmax) {
        // Factor the quintic and its derivative to avoid cancellation
        // near the cutoff, where both approach zero.
        const CoordType t = (CoordType)1.0 - uu;
        val = t * t * t * ((CoordType)1.0 + (CoordType)3.0 * uu + (CoordType)6.0 * uu2);
        der2r = -(CoordType)30.0 * uu2 * t * t / (rmax - rmin);
    } else {
        val = (CoordType)0.0;
        der2r = (CoordType)0.0;
    }
}


template <typename CoordType>
static __device__ __forceinline__
void rt_find_rq_chebyshev(CoordType* vals,
                          CoordType* ders2r,
                          int chebyshev_size,
                          CoordType rmax,
                          CoordType rmin,
                          CoordType distance_ij)
{
    CoordType ders2uu[RT_MAX_CHEBYSHEV_SIZE];
    CoordType uu = ((CoordType)2.0 * distance_ij - (rmax + rmin)) / (rmax - rmin);
    CoordType uu_coeff = (CoordType)2.0 / (rmax - rmin);

    for (int ii=0; ii<chebyshev_size; ii++) {
        if (ii == 0) {
            vals[ii] = (CoordType)1.0;
            ders2uu[ii] = (CoordType)0.0;
        } else if (ii == 1) {
            vals[ii] = uu;
            ders2uu[ii] = (CoordType)1.0;
        } else {
            vals[ii] = (CoordType)2.0 * uu * vals[ii-1] - vals[ii-2];
            ders2uu[ii] = (CoordType)2.0 * vals[ii-1]
                          + (CoordType)2.0 * uu * ders2uu[ii-1]
                          - ders2uu[ii-2];
        }
        ders2r[ii] = ders2uu[ii] * uu_coeff;
    }

    CoordType switch_val = (CoordType)0.0;
    CoordType switch_der = (CoordType)0.0;
    rt_find_switch_func<CoordType>(switch_val,
                                   switch_der,
                                   rmax,
                                   rmin,
                                   distance_ij);

    for (int ii=0; ii<chebyshev_size; ii++) {
        CoordType tmp_val = switch_val * vals[ii];
        CoordType tmp_der = switch_der * vals[ii] + switch_val * ders2r[ii];
        vals[ii] = tmp_val;
        ders2r[ii] = tmp_der;
    }
}


// 2. Shared product schedule is defined in mtpSchedule.cuh.

// 3.1. Dense-neighbor helpers (no local arrays; used only for neighbors
//      beyond the shared cache).
template <typename CoordType>
static __device__ __forceinline__
CoordType rt_powi(CoordType base, int exponent)
{
    CoordType result = (CoordType)1.0;
    for (int ii=0; ii<exponent; ii++)
        result *= base;
    return result;
}


template <typename CoordType>
static __device__ __forceinline__
void rt_cheb_single(CoordType& val,
                    CoordType& der,
                    int xi,
                    CoordType rmax,
                    CoordType rmin,
                    CoordType distance_ij)
{
    CoordType uu = ((CoordType)2.0 * distance_ij - (rmax + rmin)) / (rmax - rmin);
    CoordType uu_coeff = (CoordType)2.0 / (rmax - rmin);

    CoordType val_rb;
    CoordType der_uu;
    if (xi == 0) {
        val_rb = (CoordType)1.0;
        der_uu = (CoordType)0.0;
    } else if (xi == 1) {
        val_rb = uu;
        der_uu = (CoordType)1.0;
    } else {
        CoordType v0 = (CoordType)1.0;
        CoordType v1 = uu;
        CoordType d0 = (CoordType)0.0;
        CoordType d1 = (CoordType)1.0;
        for (int m=2; m<=xi; m++) {
            CoordType vm = (CoordType)2.0 * uu * v1 - v0;
            CoordType dm = (CoordType)2.0 * v1 + (CoordType)2.0 * uu * d1 - d0;
            v0 = v1;
            v1 = vm;
            d0 = d1;
            d1 = dm;
        }
        val_rb = v1;
        der_uu = d1;
    }

    CoordType switch_val;
    CoordType switch_der;
    rt_find_switch_func<CoordType>(switch_val, switch_der, rmax, rmin, distance_ij);

    val = switch_val * val_rb;
    der = switch_der * val_rb + switch_val * der_uu * uu_coeff;
}


// 3.2. tanh matching the reference NNMTP kernel (safe_tanh_val).
template <typename CoordType>
static __device__ __forceinline__
CoordType rt_safe_tanh(CoordType hidden_val)
{
    if (hidden_val > (CoordType)20.0)
        return (CoordType)1.0;
    if (hidden_val < (CoordType)-20.0)
        return (CoordType)-1.0;
    using std::exp;
    return (exp(hidden_val) - exp(-hidden_val))
           / (exp(hidden_val) + exp(-hidden_val));
}


// 3.3. ZBL short-range correction (same definition as descriptor/correction)
static __device__ __constant__ double RT_COVALENT_RADIUS[95] = {
  -100.0,
  0.426667, 0.613333, 1.6,     1.25333, 1.02667, 1.0,     0.946667, 0.84,    0.853333,
  0.893333, 1.86667,  1.66667, 1.50667, 1.38667, 1.46667, 1.36,     1.32,    1.28,
  2.34667,  2.05333,  1.77333, 1.62667, 1.61333, 1.46667, 1.42667,  1.38667, 1.33333,
  1.32,     1.34667,  1.45333, 1.49333, 1.45333, 1.53333, 1.46667,  1.52,    1.56,
  2.52,     2.22667,  1.96,    1.85333, 1.76,    1.65333, 1.53333,  1.50667, 1.50667,
  1.44,     1.53333,  1.64,    1.70667, 1.68,    1.68,    1.64,     1.76,    1.74667,
  2.78667,  2.34667,  2.16,    1.96,    2.10667, 2.09333, 2.08,     2.06667, 2.01333,
  2.02667,  2.01333,  2.0,     1.98667, 1.98667, 1.97333, 2.04,     1.94667, 1.82667,
  1.74667,  1.64,     1.57333, 1.54667, 1.48,    1.49333, 1.50667,  1.76,    1.73333,
  1.73333,  1.81333,  1.74667, 1.84,    1.89333, 2.68,    2.41333,  2.22667, 2.10667,
  2.02667,  2.04,     2.05333, 2.06667};


template <typename CoordType>
static __device__ __forceinline__
CoordType rt_zbl_switch(CoordType rmax,
                        CoordType rmin,
                        CoordType distance_ij)
{
    if (distance_ij < rmin)
        return (CoordType)1.0;
    if (distance_ij <= rmax) {
        CoordType uu = (distance_ij - rmin) / (rmax - rmin);
        CoordType uu2 = uu * uu;
        return uu2 * uu * (-(CoordType)6.0 * uu2 + (CoordType)15.0 * uu - (CoordType)10.0)
               + (CoordType)1.0;
    }
    return (CoordType)0.0;
}


template <typename CoordType>
static __device__ __forceinline__
CoordType rt_zbl_switch_der(CoordType rmax,
                            CoordType rmin,
                            CoordType distance_ij)
{
    if (distance_ij < rmin)
        return (CoordType)0.0;
    if (distance_ij <= rmax) {
        CoordType uu = (distance_ij - rmin) / (rmax - rmin);
        CoordType uu2 = uu * uu;
        return (uu2 * uu2 * (-(CoordType)30.0)
                + uu2 * uu * (CoordType)60.0
                - uu2 * (CoordType)30.0) / (rmax - rmin);
    }
    return (CoordType)0.0;
}


template <typename CoordType>
static __device__ __forceinline__
void rt_zbl_rmax_rmin(CoordType old_rmax,
                      CoordType typewise_factor,
                      int Zi,
                      int Zj,
                      CoordType& rmax,
                      CoordType& rmin)
{
    if (typewise_factor == (CoordType)0.0) {
        rmax = old_rmax;
        rmin = old_rmax / (CoordType)2.0;
        return;
    }
    CoordType zi = (CoordType)Zi;
    CoordType zj = (CoordType)Zj;
    CoordType cov = (CoordType)(RT_COVALENT_RADIUS[Zi] + RT_COVALENT_RADIUS[Zj]);
    CoordType typewise_rmax = typewise_factor * cov;
    if (typewise_rmax <= old_rmax) {
        rmax = typewise_rmax;
        rmin = (CoordType)0.0;
    } else {
        rmax = old_rmax;
        rmin = old_rmax / (CoordType)2.0;
    }
}


template <typename CoordType>
static __device__ __forceinline__
void rt_zbl_phi(CoordType& phi,
                CoordType& phi_der,
                int Zi,
                int Zj,
                CoordType distance_ij,
                const CoordType* ck,
                const CoordType* dk)
{
    CoordType zi_pow = pow((CoordType)Zi, (CoordType)0.23);
    CoordType zj_pow = pow((CoordType)Zj, (CoordType)0.23);
    CoordType a = (CoordType)0.46848 / (zi_pow + zj_pow);
    CoordType x = distance_ij / a;

    phi = (CoordType)0.0;
    phi_der = (CoordType)0.0;
    for (int ii=0; ii<4; ii++) {
        CoordType e = exp(-dk[ii] * x);
        phi += ck[ii] * e;
        phi_der += -ck[ii] * dk[ii] / a * e;
    }
}

// 4. EF/EFV kernel: one CUDA block per atom
//    CHEB_SIZE > 0 specializes the hot loops for a compile-time chebyshev size.
template <typename CoordType, bool WITH_VIRIAL, int CHEB_SIZE, bool SaveTraining = false>
__global__ __launch_bounds__(RT_BLOCK_SIZE, SaveTraining ? 5 : RT_MIN_BLOCKS)
void find_efv_nnmtp_rt_kernel(
    CoordType* betot_ptr,
    CoordType (*bforce)[3],
    CoordType* bvirial,
    int chebyshev_size,
    const CoordType* coeffs,
    const CoordType* w0,
    const CoordType* b0,
    const CoordType* w1,
    const CoordType* type_bias,
    int num_neurons,
    int alpha_moments_count,
    int alpha_index_basic_count,
    const int (*alpha_index_basic)[4],
    int alpha_index_times_count,
    const int (*alpha_index_times)[4],
    int alpha_scalar_moments,
    const int* alpha_moment_mapping,
    int nmus,
    int batch_size,
    int natoms_pad,
    const int* binum,
    const int* bilist,
    const int* bnumneigh,
    const int* bfirstneigh,
    const CoordType (*brcs)[3],
    const int* btypes,
    int ntypes,
    const int* type_map,
    int umax_num_neigh_atoms,
    int cache_neighbors,
    int nghost,
    CoordType rmax,
    CoordType rmin,
    const CoordType* q_scaler,
    CoordType zbl_rmax,
    CoordType zbl_typewise_factor,
    const CoordType* zbl_cks,
    const CoordType* zbl_dks,
    const int* schedule,
    CoordType* training = nullptr)
{
    extern __shared__ char smem_raw[];

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = bdim >> 5;

    const int istruct = blockIdx.y;
    const int ii = blockIdx.x;
    if (istruct >= batch_size)
        return;

    const int inum = binum[istruct];
    if (ii >= inum)
        return;

    const int cache_n = cache_neighbors;
    const int cheb = (CHEB_SIZE > 0) ? CHEB_SIZE : chebyshev_size;

    // 4.1. Shared memory layout
    //      (moments region padded to a 16-byte boundary for vectorized loads)
    const int mom_pad = (2 * alpha_moments_count + 3) & ~3;
    CoordType* s_mom = (CoordType*)smem_raw;
    CoordType* s_dmom = s_mom + alpha_moments_count;
    CoordType* s_invdp = s_mom + mom_pad;
    CoordType* s_cp = s_invdp + cache_n * RT_KMAX;
    CoordType* s_S = s_cp + cache_n * RT_KMAX * 3;
    CoordType* s_D = s_S + cache_n * nmus;
    CoordType* s_vec = s_D + cache_n * nmus;
    CoordType* s_dist = s_vec + cache_n * 3;
    CoordType* s_red = s_dist + cache_n;
    CoordType* s_h = s_red + nwarps;
    CoordType* s_act = s_h + num_neurons;
    CoordType* s_fcenter = s_act + num_neurons;
    CoordType* s_virial = s_fcenter + 3;
    // The EF kernel does not allocate the 9 virial floats; this keeps its
    // shared footprint small enough for six resident blocks per SM.
    int* s_type = (int*)(WITH_VIRIAL ? (s_virial + 9) : (s_fcenter + 3));
    int* s_basic = s_type + cache_n;

    // 4.2. Atom and neighbor list
    const int center = bilist[istruct * natoms_pad + ii];
    const int snumneigh = bnumneigh[istruct * natoms_pad + center];
    const int* sfirstneigh = bfirstneigh
                             + (istruct * natoms_pad + center) * umax_num_neigh_atoms;
    const CoordType (*srcs)[3] = brcs
                                 + (istruct * natoms_pad + center) * umax_num_neigh_atoms;
    const int* types = btypes + istruct * (natoms_pad + nghost);
    const int type_central = types[center];
    CoordType (*force)[3] = &bforce[istruct * (natoms_pad + nghost)];

    // 4.3. Init shared memory
#if !RT_SKIP_INIT
    for (int i=tid; i<alpha_moments_count; i+=bdim) {
        s_mom[i] = (CoordType)0.0;
        s_dmom[i] = (CoordType)0.0;
    }
    for (int q=tid; q<alpha_index_basic_count; q+=bdim) {
        const int mu = alpha_index_basic[q][0];
        const int ex0 = alpha_index_basic[q][1];
        const int ex1 = alpha_index_basic[q][2];
        const int ex2 = alpha_index_basic[q][3];
        s_basic[q] = mu | (ex0 << 8) | (ex1 << 12) | (ex2 << 16);
    }
    if (tid < 3)
        s_fcenter[tid] = (CoordType)0.0;
    if (WITH_VIRIAL) {
        for (int v=tid; v<9; v+=bdim)
            s_virial[v] = (CoordType)0.0;
    }
#endif
    __syncthreads();

    // 4.4. ZBL short-range correction (fused; same definition as the
    //       standalone correction module, evaluated in scaled units).
    if (zbl_rmax > (CoordType)0.0) {
        const int Zi = type_map[type_central];
        for (int n=tid; n<snumneigh; n+=bdim) {
            const CoordType v0 = srcs[n][0];
            const CoordType v1 = srcs[n][1];
            const CoordType v2 = srcs[n][2];
            const CoordType dist = sqrt(v0*v0 + v1*v1 + v2*v2);
            if (dist > zbl_rmax)
                continue;

            const int type_outer = types[sfirstneigh[n]];
            const int Zj = type_map[type_outer];
            CoordType pair_rmax;
            CoordType pair_rmin;
            rt_zbl_rmax_rmin<CoordType>(zbl_rmax,
                                        zbl_typewise_factor,
                                        Zi, Zj,
                                        pair_rmax, pair_rmin);
            if (dist > pair_rmax)
                continue;

            const CoordType* ck = zbl_cks + (type_central*ntypes + type_outer)*4;
            const CoordType* dk = zbl_dks + (type_central*ntypes + type_outer)*4;
            CoordType phi;
            CoordType phi_der;
            rt_zbl_phi<CoordType>(phi, phi_der, Zi, Zj, dist, ck, dk);

            const CoordType sw = rt_zbl_switch<CoordType>(pair_rmax, pair_rmin, dist);
            const CoordType swd = rt_zbl_switch_der<CoordType>(pair_rmax, pair_rmin, dist);
            const CoordType k_c_sp = (CoordType)14.399645;
            const CoordType A = k_c_sp * (CoordType)(Zi*Zj) / dist;
            const CoordType A_der = -k_c_sp * (CoordType)(Zi*Zj) / (dist*dist);
            const CoordType F = A_der*phi*sw + A*phi_der*sw + A*phi*swd;
            const CoordType inv_dist = (CoordType)1.0 / dist;

            atomicAdd(&betot_ptr[istruct], (CoordType)0.5 * A * phi * sw);
            atomicAdd(&force[center][0], F * v0 * inv_dist);
            atomicAdd(&force[center][1], F * v1 * inv_dist);
            atomicAdd(&force[center][2], F * v2 * inv_dist);

            if (WITH_VIRIAL) {
                const CoordType fv0 = (CoordType)0.5 * F * v0 * inv_dist;
                const CoordType fv1 = (CoordType)0.5 * F * v1 * inv_dist;
                const CoordType fv2 = (CoordType)0.5 * F * v2 * inv_dist;
                atomicAdd(&s_virial[0], -v0 * fv0);
                atomicAdd(&s_virial[1], -v0 * fv1);
                atomicAdd(&s_virial[2], -v0 * fv2);
                atomicAdd(&s_virial[3], -v1 * fv0);
                atomicAdd(&s_virial[4], -v1 * fv1);
                atomicAdd(&s_virial[5], -v1 * fv2);
                atomicAdd(&s_virial[6], -v2 * fv0);
                atomicAdd(&s_virial[7], -v2 * fv1);
                atomicAdd(&s_virial[8], -v2 * fv2);
            }
        }
    }
    __syncthreads();

    // Reuse the same shared memory for successive neighbour tiles.
    // The reverse pass consumes the last tile first, so short rows
    // only evaluate geometry and radial channels once.
    auto fill_tile = [&](int start, int num_cached) {
    #if !RT_SKIP_CACHE
        for (int n=tid; n<num_cached; n+=bdim) {
            const CoordType v0 = srcs[start+n][0];
            const CoordType v1 = srcs[start+n][1];
            const CoordType v2 = srcs[start+n][2];
            const CoordType dist = sqrt(v0*v0 + v1*v1 + v2*v2);

            s_vec[n*3 + 0] = v0;
            s_vec[n*3 + 1] = v1;
            s_vec[n*3 + 2] = v2;
            s_dist[n] = dist;

            // Neighbours outside the model cutoff are never used; the energy and
            // force phases skip them via s_dist, so skip the expensive cache
            // terms here as well.
            if (dist > rmax)
                continue;

            CoordType* invdp = s_invdp + n * RT_KMAX;
            CoordType* cp = s_cp + n * RT_KMAX * 3;
            const CoordType inv = (CoordType)1.0 / dist;
            invdp[0] = (CoordType)1.0;
            for (int kk=1; kk<RT_KMAX; kk++)
                invdp[kk] = invdp[kk-1] * inv;
            CoordType px = (CoordType)1.0;
            CoordType py = (CoordType)1.0;
            CoordType pz = (CoordType)1.0;
            for (int kk=0; kk<RT_KMAX; kk++) {
                cp[kk*3 + 0] = px;
                cp[kk*3 + 1] = py;
                cp[kk*3 + 2] = pz;
                px *= v0;
                py *= v1;
                pz *= v2;
            }

            const int type_outer = types[sfirstneigh[start+n]];
            s_type[n] = type_outer;
        }

        // Both stages must use the same rounded distance at the cutoff.
        // Recomputing it can leave a channel unwritten when FMA contraction
        // differs between the geometry and radial loops.
        __syncthreads();
        for (int q=tid; q<num_cached*nmus; q+=bdim) {
            const int n = q % num_cached;
            const int mu = q / num_cached;
            const CoordType dist = s_dist[n];
            if (dist > rmax)
                continue;
            const int outer = s_type[n];
            const CoordType* coeff = coeffs + ((type_central*ntypes + outer)*nmus + mu)*cheb;
            CoordType sw, ds;
            rt_find_switch_func(sw, ds, rmax, rmin, dist);
            const CoordType u = (2*dist - (rmax+rmin)) / (rmax-rmin);
            const CoordType du = (CoordType)2 / (rmax-rmin);
            CoordType v0 = 1, v1 = u, d0 = 0, d1 = 1;
            CoordType sum = 0, deriv = 0;
            for (int xi=0; xi<cheb; ++xi) {
                if (xi >= 2) {
                    const CoordType v = 2*u*v1 - v0;
                    const CoordType d = 2*v1 + 2*u*d1 - d0;
                    v0 = v1;
                    v1 = v;
                    d0 = d1;
                    d1 = d;
                }
                const CoordType value = xi == 0 ? v0 : v1;
                const CoordType dv = xi == 0 ? d0 : d1;
                const CoordType weight = coeff[xi];
                sum += weight * (sw * value);
                deriv += weight * (ds * value + sw * dv * du);
            }
            s_S[n*nmus + mu] = sum;
            s_D[n*nmus + mu] = deriv;
        }
    #endif
    };

    int start = 0;
    int num_cached = min(snumneigh, cache_n);
    for (;;) {
        fill_tile(start, num_cached);
        __syncthreads();

        // 4.5. Basic moments
    #if !RT_SKIP_ENERGY
        for (int i=tid; i<alpha_index_basic_count; i+=bdim) {
            const int packed_basic = s_basic[i];
            const int mu = packed_basic & 0xFF;
            const int ex0 = (packed_basic >> 8) & 0xF;
            const int ex1 = (packed_basic >> 12) & 0xF;
            const int ex2 = (packed_basic >> 16) & 0xF;
            const int k = ex0 + ex1 + ex2;

            CoordType acc = start ? s_mom[i] : CoordType(0);

            #pragma unroll 4
            for (int n=0; n<num_cached; ++n) {
                const CoordType dist = s_dist[n];
                if (dist > rmax)
                    continue;
                const CoordType* cp_p = s_cp + n * RT_KMAX * 3;
                const CoordType powk = s_invdp[n * RT_KMAX + k];
                const CoordType mult0 = cp_p[ex0*3 + 0] * cp_p[ex1*3 + 1] * cp_p[ex2*3 + 2];
                acc += s_S[n*nmus + mu] * mult0 * powk;
            }
            // Only use the uncached fallback if no shared tile fits.
            for (int n=0; !cache_n && n<snumneigh; ++n) {
                const CoordType v0 = srcs[n][0];
                const CoordType v1 = srcs[n][1];
                const CoordType v2 = srcs[n][2];
                const CoordType dist = sqrt(v0*v0 + v1*v1 + v2*v2);
                if (dist > rmax)
                    continue;
                const int type_outer = types[sfirstneigh[n]];
                const CoordType mult0 = rt_powi(v0, ex0) * rt_powi(v1, ex1) * rt_powi(v2, ex2);
                const CoordType powk = rt_powi((CoordType)1.0 / dist, k);
                const CoordType* c_mu = coeffs
                    + ((type_central * ntypes + type_outer) * nmus + mu) * cheb;
                CoordType s_mu = (CoordType)0.0;
                for (int xi=0; xi<cheb; xi++) {
                    CoordType ch;
                    CoordType dch;
                    rt_cheb_single<CoordType>(ch, dch, xi, rmax, rmin, dist);
                    s_mu += c_mu[xi] * ch;
                }
                acc += s_mu * mult0 * powk;
            }

            s_mom[i] = acc;
        }
    #endif
        __syncthreads();
        if (!cache_n || start + num_cached == snumneigh)
            break;
        start += num_cached;
        num_cached = min(snumneigh - start, cache_n);
    }

    // 4.6. Forward moment chain
#if !RT_SKIP_CHAIN
    mtp_schedule::apply<false>(schedule, alpha_moments_count, alpha_index_times_count,
                               s_mom, s_dmom);
#endif

    // 4.7. NN energy and seed of the reverse chain
    const CoordType* w0_tc = w0 + (size_t)type_central * num_neurons * alpha_scalar_moments;
    const CoordType* b0_tc = b0 + (size_t)type_central * num_neurons;
    const CoordType* w1_tc = w1 + (size_t)type_central * num_neurons;

#if RT_SKIP_SEED
    __syncthreads();
#else
    {
        // A warp evaluates a tile of neurons, sharing the descriptor
        // normalization. Preserve the original lane order within each dot.
        constexpr int tile = 4;
        for (int p=warp*tile; p<num_neurons; p+=nwarps*tile) {
            CoordType dot[tile] = {};
            for (int k=lane; k<alpha_scalar_moments; k+=32) {
                const CoordType x = s_mom[alpha_moment_mapping[k]] / q_scaler[k];
                #pragma unroll
                for (int j=0; j<tile; ++j)
                    if (p+j < num_neurons)
                        dot[j] += w0_tc[(size_t)(p+j) * alpha_scalar_moments + k] * x;
            }
            for (int offset=16; offset>0; offset>>=1) {
                #pragma unroll
                for (int j=0; j<tile; ++j)
                    dot[j] += __shfl_down_sync(0xffffffff, dot[j], offset);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j=0; j<tile; ++j)
                    if (p+j < num_neurons)
                        s_h[p+j] = dot[j] + b0_tc[p+j];
            }
        }
        __syncthreads();

        // Apply tanh across neurons and publish all reverse weights at
        // the energy reduction barrier.
        CoordType partial = (CoordType)0.0;
        for (int p=tid; p<num_neurons; p+=bdim) {
            const CoordType h = rt_safe_tanh<CoordType>(s_h[p]);
            s_act[p] = w1_tc[p] * ((CoordType)1.0 - h * h);
            partial += w1_tc[p] * h;
        }

        for (int offset=16; offset>0; offset>>=1)
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        if (lane == 0)
            s_red[warp] = partial;
        __syncthreads();

        if (tid == 0) {
            CoordType e_site = type_bias[type_central];
            for (int w=0; w<nwarps; w++)
                e_site += s_red[w];
            atomicAdd(&betot_ptr[istruct], e_site);
        }

        // Reverse seeds: dmom[map[k]] = sum_p w1[p] (1 - h_p^2) w0[p,k] / q_k
        for (int k=tid; k<alpha_scalar_moments; k+=bdim) {
            CoordType acc = (CoordType)0.0;
            #pragma unroll 4
            for (int p=0; p<num_neurons; p++)
                acc += s_act[p] * w0_tc[(size_t)p * alpha_scalar_moments + k];
            s_dmom[alpha_moment_mapping[k]] += acc / q_scaler[k];
        }
        __syncthreads();
    }
#endif

    // 4.8. Backward moment chain
#if !RT_SKIP_CHAIN
    mtp_schedule::apply<true>(schedule, alpha_moments_count, alpha_index_times_count,
                               s_mom, s_dmom);
#endif

    // The training specialization retains primal moments and their
    // *complete* adjoints, including non-scalar intermediates. The default
    // inference instantiation has no state writes.
    if constexpr (SaveTraining) {
        CoordType* site = training + (size_t(istruct)*natoms_pad + center)
                                   * (2*alpha_moments_count + num_neurons);
        for (int k=tid; k<2*alpha_moments_count; k+=bdim)
            site[k] = s_mom[k];
        for (int p=tid; p<num_neurons; p+=bdim)
            site[2*alpha_moments_count+p] = rt_safe_tanh(s_h[p]);
    }

    // 4.9. Forces and virial
#if !RT_SKIP_FORCE
    for (;;) {
        int first_generic = 0;
        if constexpr (std::is_same<CoordType, float>::value && CHEB_SIZE == 8) {
            static_assert(RT_BLOCK_SIZE % 32 == 0);
            constexpr int degree = SaveTraining ? 7 : RT_POLY_DEGREE;
            if (nmus == (degree+1)/2+1 && (schedule[1] & mtp_schedule::ORDERED)) {
                mtp_polynomial::cached_forces<degree, RT_KMAX, RT_BLOCK_SIZE/32, WITH_VIRIAL, SaveTraining>(
                    num_cached, nmus, rmax, s_dist, s_vec, s_invdp, s_S, s_D,
                    s_dmom, s_cp, sfirstneigh+start, force, s_fcenter, s_virial);
                first_generic = num_cached;
            }
        }
        for (int n=first_generic+warp; n<(cache_n ? num_cached : snumneigh); n+=nwarps) {
            CoordType vec[3];
            CoordType dist;
            int type_outer;

            if (n < cache_n) {
                dist = s_dist[n];
                if (dist > rmax)
                    continue;
                vec[0] = s_vec[n*3 + 0];
                vec[1] = s_vec[n*3 + 1];
                vec[2] = s_vec[n*3 + 2];
                type_outer = s_type[n];
            } else {
                vec[0] = srcs[n][0];
                vec[1] = srcs[n][1];
                vec[2] = srcs[n][2];
                dist = sqrt(vec[0]*vec[0] + vec[1]*vec[1] + vec[2]*vec[2]);
                if (dist > rmax)
                    continue;
                type_outer = types[sfirstneigh[start+n]];
            }

            const CoordType inv_dist = (CoordType)1.0 / dist;
            const CoordType vs0 = vec[0] * inv_dist;
            const CoordType vs1 = vec[1] * inv_dist;
            const CoordType vs2 = vec[2] * inv_dist;
            CoordType f0 = (CoordType)0.0;
            CoordType f1 = (CoordType)0.0;
            CoordType f2 = (CoordType)0.0;

            if (n < cache_n) {
                const CoordType* invdp_p = s_invdp + n * RT_KMAX;
                const CoordType* cp_p = s_cp + n * RT_KMAX * 3;

                // Differentiate the Cartesian monomial directly. A zero
                // exponent multiplies the clamped power by zero. No component
                // division or special reduction is needed for axis-aligned bonds.
                CoordType radial = 0;
                CoordType ax = 0, ay = 0, az = 0;
                for (int i=lane; i<alpha_index_basic_count; i+=32) {
                    const CoordType dmom = s_dmom[i];
                    const int packed_basic = s_basic[i];
                    const int mu = packed_basic & 0xFF;
                    const int ex0 = (packed_basic >> 8) & 0xF;
                    const int ex1 = (packed_basic >> 12) & 0xF;
                    const int ex2 = (packed_basic >> 16) & 0xF;
                    const int k = ex0 + ex1 + ex2;

                    const CoordType powk = invdp_p[k];
                    const CoordType mult0 = cp_p[ex0*3 + 0] * cp_p[ex1*3 + 1] * cp_p[ex2*3 + 2];
                    const CoordType w = s_S[n*nmus + mu];
                    const CoordType dw = s_D[n*nmus + mu];
                    const CoordType Mval = mult0 * powk;

                    radial += dmom * Mval * (dw - w * k * inv_dist);
                    const CoordType fac = dmom * w * powk;
                    const CoordType x = cp_p[ex0*3], y = cp_p[ex1*3+1], z = cp_p[ex2*3+2];
                    ax += fac * ex0 * cp_p[max(0,ex0-1)*3] * y * z;
                    ay += fac * ex1 * x * cp_p[max(0,ex1-1)*3+1] * z;
                    az += fac * ex2 * x * y * cp_p[max(0,ex2-1)*3+2];
                }
                f0 = ax + vs0 * radial;
                f1 = ay + vs1 * radial;
                f2 = az + vs2 * radial;
            } else {
                const int type_outer_dense = type_outer;
                for (int i=lane; i<alpha_index_basic_count; i+=32) {
                    const CoordType dmom = s_dmom[i];
                    const int packed_basic = s_basic[i];
                    const int mu = packed_basic & 0xFF;
                    const int ex0 = (packed_basic >> 8) & 0xF;
                    const int ex1 = (packed_basic >> 12) & 0xF;
                    const int ex2 = (packed_basic >> 16) & 0xF;
                    const int k = ex0 + ex1 + ex2;

                    const CoordType mult0 = rt_powi(vec[0], ex0)
                                            * rt_powi(vec[1], ex1)
                                            * rt_powi(vec[2], ex2);
                    const CoordType powk = rt_powi(inv_dist, k);
                    const CoordType Mval = mult0 * powk;

                    const CoordType Bd0 = (ex0 != 0)
                        ? (CoordType)ex0 * rt_powi(vec[0], ex0-1) * rt_powi(vec[1], ex1) * rt_powi(vec[2], ex2)
                        : (CoordType)0.0;
                    const CoordType Bd1 = (ex1 != 0)
                        ? (CoordType)ex1 * rt_powi(vec[0], ex0) * rt_powi(vec[1], ex1-1) * rt_powi(vec[2], ex2)
                        : (CoordType)0.0;
                    const CoordType Bd2 = (ex2 != 0)
                        ? (CoordType)ex2 * rt_powi(vec[0], ex0) * rt_powi(vec[1], ex1) * rt_powi(vec[2], ex2-1)
                        : (CoordType)0.0;

                    const CoordType ck = -(CoordType)k * powk * inv_dist * inv_dist;
                    const CoordType P0 = Bd0 * powk + mult0 * ck * vec[0];
                    const CoordType P1 = Bd1 * powk + mult0 * ck * vec[1];
                    const CoordType P2 = Bd2 * powk + mult0 * ck * vec[2];

                    const CoordType* c_mu = coeffs
                        + ((type_central * ntypes + type_outer_dense) * nmus + mu) * cheb;
                    CoordType S_mu = (CoordType)0.0;
                    CoordType D_mu = (CoordType)0.0;
                    for (int xi=0; xi<cheb; xi++) {
                        CoordType ch;
                        CoordType dch;
                        rt_cheb_single<CoordType>(ch, dch, xi, rmax, rmin, dist);
                        const CoordType cf = c_mu[xi];
                        S_mu += cf * ch;
                        D_mu += cf * dch;
                    }

                    f0 += dmom * (D_mu * vs0 * Mval + S_mu * P0);
                    f1 += dmom * (D_mu * vs1 * Mval + S_mu * P1);
                    f2 += dmom * (D_mu * vs2 * Mval + S_mu * P2);
                }
            }

            for (int offset=16; offset>0; offset>>=1) {
                f0 += __shfl_down_sync(0xffffffff, f0, offset);
                f1 += __shfl_down_sync(0xffffffff, f1, offset);
                f2 += __shfl_down_sync(0xffffffff, f2, offset);
            }

            if (lane == 0) {
                const int neigh_idx = sfirstneigh[start+n];

                atomicAdd(&s_fcenter[0], f0);
                atomicAdd(&s_fcenter[1], f1);
                atomicAdd(&s_fcenter[2], f2);
                atomicAdd(&force[neigh_idx][0], -f0);
                atomicAdd(&force[neigh_idx][1], -f1);
                atomicAdd(&force[neigh_idx][2], -f2);

                if (WITH_VIRIAL) {
                    atomicAdd(&s_virial[0], -f0 * vec[0]);
                    atomicAdd(&s_virial[1], -f0 * vec[1]);
                    atomicAdd(&s_virial[2], -f0 * vec[2]);
                    atomicAdd(&s_virial[3], -f1 * vec[0]);
                    atomicAdd(&s_virial[4], -f1 * vec[1]);
                    atomicAdd(&s_virial[5], -f1 * vec[2]);
                    atomicAdd(&s_virial[6], -f2 * vec[0]);
                    atomicAdd(&s_virial[7], -f2 * vec[1]);
                    atomicAdd(&s_virial[8], -f2 * vec[2]);
                }
            }
        }
        if (start == 0)
            break;
        __syncthreads();  // All partial forces have left the power cache.
        start -= cache_n;
        num_cached = cache_n;
        fill_tile(start, num_cached);
        __syncthreads();
    }
#endif

    // 4.10. Flush center force and virial
    __syncthreads();
#if !RT_SKIP_FLUSH
    for (int v=tid; v<3; v+=bdim)
        atomicAdd(&force[center][v], s_fcenter[v]);
    if (WITH_VIRIAL) {
        for (int v=tid; v<9; v+=bdim)
            atomicAdd(&bvirial[istruct * 9 + v], s_virial[v]);
    }
#endif
}


};  // namespace : nnmtp_rt
};  // namespace : ai2pot


#endif
