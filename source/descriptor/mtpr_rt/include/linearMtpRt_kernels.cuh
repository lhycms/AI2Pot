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

#ifndef AI2POT_MTPR_RT_KERNELS_CUH
#define AI2POT_MTPR_RT_KERNELS_CUH
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <stdio.h>
#include <type_traits>


namespace ai2pot {
namespace mtpr_rt {

// 1. Compile-time limits (MAX_MTP_LEVEL <= 20 => max exponent sum = 8)
constexpr int RT_KMAX = 9;        // exponent powers 0 .. 8
constexpr int RT_MAX_CHEBYSHEV_SIZE = 20;
// 40 cached neighbours fit six blocks per SM (with the 1 KiB driver block
// overhead); the model cutoff removes the remaining neighbours anyway, and
// the pair sorts the nearest neighbours first.
constexpr int RT_CACHE_NEIGHBORS = 40;
constexpr int RT_BLOCK_SIZE = 256;
constexpr int RT_MIN_BLOCKS = 6;
constexpr int RT_SCHEDULE_EXTRA = 2;   // [max_degree, max_exponent_sum]
constexpr int RT_SCHEDULE_PASSES = 8;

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


// 2. Build per-model schedule
//    layout (int32):
//      [0] max_degree, [1] max_exponent_sum (-1 for compact edges),
//      deg (M)  forward offsets (M+1)  [align16] forward packed entries (4T)
//      forward cursors (M)  backward offsets (M+1)  [align16] backward packed
//      entries (8T)  backward cursors (M)
//    Forward entry: (a, b, c, 0)  => mom[d] += c * mom[a] * mom[b]
//    Backward entry: (d, c, other, 0) => dmom[target] += dmom[d] * c * mom[other]
static __device__
void rt_scan_offsets_rt(int* off,
                        int num,
                        int* s_chunk)
{
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int chunk = (num + bdim - 1) / bdim;
    const int start = tid * chunk;
    const int end = min(start + chunk, num);

    int run = 0;
    for (int i=start; i<end; i++) {
        int tmp = off[i];
        off[i] = run;
        run += tmp;
    }
    s_chunk[tid] = run;
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int i=0; i<bdim; i++) {
            int tmp = s_chunk[i];
            s_chunk[i] = acc;
            acc += tmp;
        }
        s_chunk[bdim] = acc;
    }
    __syncthreads();

    int base = s_chunk[tid];
    for (int i=start; i<end; i++)
        off[i] += base;

    if (tid == 0)
        off[num] = s_chunk[bdim];
    __syncthreads();
}


// Three ten-bit indices fit in one word. The coefficient retains all 32
// bits. Keep the original gather schedule for small models and doubles.
static __device__ __forceinline__
int2 rt_edge(int lhs, int rhs, int dst, int coeff)
{
    return make_int2(lhs | (rhs << 10) | (dst << 20), coeff);
}

__global__
void build_schedule_rt_kernel(
    bool compact,
    int alpha_moments_count,
    int alpha_index_basic_count,
    int alpha_index_times_count,
    const int (*alpha_index_basic)[4],
    const int (*alpha_index_times)[4],
    int* schedule)
{
    extern __shared__ int smem_prep[];
    int* s_deg = smem_prep;
    int* s_chunk = s_deg + alpha_moments_count;

    int p = RT_SCHEDULE_EXTRA;
    int* deg = schedule + p;
    p += alpha_moments_count;
    int* fwd_off = schedule + p;
    p += alpha_moments_count + 1;
    p = (p + 3) & ~3;
    int4* fwd_packed = (int4*)(schedule + p);
    p += 4 * alpha_index_times_count;
    int* fwd_cur = schedule + p;
    p += alpha_moments_count;
    int* bwd_off = schedule + p;
    p += alpha_moments_count + 1;
    p = (p + 3) & ~3;
    int4* bwd_packed = (int4*)(schedule + p);
    p += 8 * alpha_index_times_count;
    int* bwd_cur = schedule + p;
    p += alpha_moments_count;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    for (int i=tid; i<alpha_moments_count; i+=bdim) {
        s_deg[i] = (i < alpha_index_basic_count) ? 1 : 0;
        fwd_off[i] = 0;
        bwd_off[i] = 0;
    }
    if (tid == 0) {
        fwd_off[alpha_moments_count] = 0;
        bwd_off[alpha_moments_count] = 0;
    }
    __syncthreads();

    for (int pass=0; pass<RT_SCHEDULE_PASSES; pass++) {
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int d = alpha_index_times[t][3];
            if (s_deg[d] == 0 && s_deg[a] > 0 && s_deg[b] > 0)
                s_deg[d] = s_deg[a] + s_deg[b];
        }
        __syncthreads();
    }

    __shared__ int s_max_deg;
    __shared__ int s_max_exp;
    if (tid == 0) {
        s_max_deg = 1;
        s_max_exp = 0;
    }
    __syncthreads();

    for (int i=tid; i<alpha_moments_count; i+=bdim) {
        int tmp_deg = s_deg[i] > 0 ? s_deg[i] : 1;
        atomicMax(&s_max_deg, tmp_deg);
        deg[i] = tmp_deg;
    }
    for (int i=tid; i<alpha_index_basic_count; i+=bdim) {
        int tmp_k = alpha_index_basic[i][1] + alpha_index_basic[i][2] + alpha_index_basic[i][3];
        atomicMax(&s_max_exp, tmp_k);
    }
    __syncthreads();

    if (compact) {
        // Group edges by destination level. Forward and reverse have different
        // destinations. Use the existing CSR offset and cursor workspace.
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            const int* row = alpha_index_times[t];
            const int4 e = make_int4(row[0], row[1], row[2], row[3]);
            atomicAdd(fwd_off + deg[e.w]-1, 1);
            atomicAdd(bwd_off + deg[e.x]-1, 1);
            atomicAdd(bwd_off + deg[e.y]-1, 1);
        }
        __syncthreads();
        rt_scan_offsets_rt(fwd_off, s_max_deg, s_chunk);
        rt_scan_offsets_rt(bwd_off, s_max_deg, s_chunk);
        for (int i=tid; i<s_max_deg; i+=bdim) {
            fwd_cur[i] = fwd_off[i];
            bwd_cur[i] = bwd_off[i];
        }
        __syncthreads();
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            const int* row = alpha_index_times[t];
            const int4 e = make_int4(row[0], row[1], row[2], row[3]);
            ((int2*)fwd_packed)[atomicAdd(fwd_cur + deg[e.w]-1, 1)] = rt_edge(e.x, e.y, e.w, e.z);
            ((int2*)bwd_packed)[atomicAdd(bwd_cur + deg[e.x]-1, 1)] = rt_edge(e.w, e.y, e.x, e.z);
            ((int2*)bwd_packed)[atomicAdd(bwd_cur + deg[e.y]-1, 1)] = rt_edge(e.w, e.x, e.y, e.z);
        }
        __syncthreads();
    } else {
        // CSR counts
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int d = alpha_index_times[t][3];
            atomicAdd(&fwd_off[d], 1);
            atomicAdd(&bwd_off[a], 1);
            atomicAdd(&bwd_off[b], 1);
        }
        __syncthreads();

        rt_scan_offsets_rt(fwd_off, alpha_moments_count, s_chunk);
        rt_scan_offsets_rt(bwd_off, alpha_moments_count, s_chunk);

        // Forward scatter: packed (a, b, c)
        for (int i=tid; i<alpha_moments_count; i+=bdim)
            fwd_cur[i] = fwd_off[i];
        __syncthreads();
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int c = alpha_index_times[t][2];
            int d = alpha_index_times[t][3];
            int pos = atomicAdd(&fwd_cur[d], 1);
            fwd_packed[pos] = make_int4(a, b, c, 0);
        }
        __syncthreads();

        // Backward scatter: packed (d, c, other)
        for (int i=tid; i<alpha_moments_count; i+=bdim)
            bwd_cur[i] = bwd_off[i];
        __syncthreads();
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int c = alpha_index_times[t][2];
            int d = alpha_index_times[t][3];
            int pos_a = atomicAdd(&bwd_cur[a], 1);
            bwd_packed[pos_a] = make_int4(d, c, b, 0);
            int pos_b = atomicAdd(&bwd_cur[b], 1);
            bwd_packed[pos_b] = make_int4(d, c, a, 0);
        }
        __syncthreads();
    }
    if (tid == 0) {
        schedule[0] = s_max_deg;
        schedule[1] = compact ? -1 : s_max_exp;
    }
}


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



// 3.2. ZBL short-range correction (same definition as descriptor/correction)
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
    // The covalent-radius table stores angstrom-like values on the same scale
    // as the model distances (see descriptor/correction/zbl_utilities.cuh).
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
template <typename CoordType, bool WITH_VIRIAL, int CHEB_SIZE>
__global__ __launch_bounds__(RT_BLOCK_SIZE, RT_MIN_BLOCKS)
void find_efv_rt_kernel(
    CoordType* betot_ptr,
    CoordType (*bforce)[3],
    CoordType* bvirial,
    int chebyshev_size,
    CoordType scaling,
    const CoordType* coeffs,
    const CoordType* linear_coeffs,
    const CoordType* type_bias,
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
    const int* schedule)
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
    CoordType* s_fcenter = s_red + nwarps;
    CoordType* s_virial = s_fcenter + 3;
    // The EF kernel does not allocate the 9 virial floats; this keeps its
    // shared footprint at 16 KiB so six blocks fit per SM.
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

    // 4.4. Cache neighbor geometry/radial terms
    const int num_cached = min(snumneigh, cache_n);
#if !RT_SKIP_CACHE
    for (int n=tid; n<num_cached; n+=bdim) {
        const CoordType v0 = srcs[n][0];
        const CoordType v1 = srcs[n][1];
        const CoordType v2 = srcs[n][2];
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

        const int type_outer = types[sfirstneigh[n]];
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
            const CoordType weight = coeff[xi] * scaling;
            sum += weight * (sw * value);
            deriv += weight * (ds * value + sw * dv * du);
        }
        s_S[n*nmus + mu] = sum;
        s_D[n*nmus + mu] = deriv;
    }
#endif

    // 4.4b. ZBL short-range correction (fused; same definition as the
    //       standalone correction module, evaluated in scaled units).
    //       It does not depend on the cached radial terms, so it runs before
    //       the barrier below to overlap with the (sparse) cache phase.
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

    // 4.5. Basic moments
#if !RT_SKIP_ENERGY
    for (int i=tid; i<alpha_index_basic_count; i+=bdim) {
        const int packed_basic = s_basic[i];
        const int mu = packed_basic & 0xFF;
        const int ex0 = (packed_basic >> 8) & 0xF;
        const int ex1 = (packed_basic >> 12) & 0xF;
        const int ex2 = (packed_basic >> 16) & 0xF;
        const int k = ex0 + ex1 + ex2;

        CoordType acc = (CoordType)0.0;

        for (int n=0; n<snumneigh; n++) {
            if (n < cache_n) {
                const CoordType dist = s_dist[n];
                if (dist > rmax)
                    continue;
                const CoordType* cp_p = s_cp + n * RT_KMAX * 3;
                const CoordType powk = s_invdp[n * RT_KMAX + k];
                const CoordType mult0 = cp_p[ex0*3 + 0] * cp_p[ex1*3 + 1] * cp_p[ex2*3 + 2];
                acc += s_S[n*nmus + mu] * mult0 * powk;
            } else {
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
                    s_mu += c_mu[xi] * scaling * ch;
                }
                acc += s_mu * mult0 * powk;
            }
        }

        s_mom[i] = acc;
    }
#endif
    __syncthreads();

    // 4.6. Forward moment chain (level by level, CSR gather)
    const bool compact = schedule[1] < 0;
    const int max_deg = schedule[0];
    const int* d_deg = schedule + RT_SCHEDULE_EXTRA;
    const int* fwd_off = d_deg + alpha_moments_count;
    int fwd_packed_pos = RT_SCHEDULE_EXTRA + alpha_moments_count
                         + alpha_moments_count + 1;
    fwd_packed_pos = (fwd_packed_pos + 3) & ~3;
    const int4* fwd_packed = (const int4*)(schedule + fwd_packed_pos);
    const int* fwd_cur = schedule + fwd_packed_pos + 4 * alpha_index_times_count;
    const int* bwd_off = fwd_cur + alpha_moments_count;
    int bwd_packed_pos = (int)(bwd_off - schedule) + alpha_moments_count + 1;
    bwd_packed_pos = (bwd_packed_pos + 3) & ~3;
    const int4* bwd_packed = (const int4*)(schedule + bwd_packed_pos);
#if !RT_SKIP_CHAIN
    if (compact) {
        for (int level=2; level<=max_deg; level++) {
            const int stop = fwd_off[level];
            for (int j=fwd_off[level-1]+tid; j<stop; j+=bdim) {
                const int2 v = __ldg(((const int2*)fwd_packed)+j);
                const int4 e = make_int4(v.x&1023,(v.x>>10)&1023,v.y,v.x>>20);
                atomicAdd(&s_mom[e.w], s_mom[e.x] * (CoordType)e.z * s_mom[e.y]);
            }
            __syncthreads();
        }
    } else {
        for (int level=2; level<=max_deg; level++) {
            for (int m=tid; m<alpha_moments_count; m+=bdim) {
                if (d_deg[m] != level)
                    continue;
                CoordType val = (CoordType)0.0;
                const int jstart = fwd_off[m];
                const int jend = fwd_off[m+1];
                int j = jstart;
                for (; j+1<jend; j+=2) {
                    const int4 e0 = __ldg(&fwd_packed[j]);
                    const int4 e1 = __ldg(&fwd_packed[j+1]);
                    val += (CoordType)e0.z * s_mom[e0.x] * s_mom[e0.y]
                           + (CoordType)e1.z * s_mom[e1.x] * s_mom[e1.y];
                }
                if (j < jend) {
                    const int4 e0 = __ldg(&fwd_packed[j]);
                    val += (CoordType)e0.z * s_mom[e0.x] * s_mom[e0.y];
                }
                s_mom[m] = val;
            }
            __syncthreads();
        }
    }
#endif

    // 4.7. Energy and seed of the reverse chain
#if RT_SKIP_SEED
    __syncthreads();
#else
    {
        CoordType partial = (CoordType)0.0;
        for (int i=tid; i<alpha_scalar_moments; i+=bdim) {
            CoordType lin = linear_coeffs[i] / q_scaler[i];
            const int mom_idx = alpha_moment_mapping[i];
            partial += lin * s_mom[mom_idx];
            s_dmom[mom_idx] = lin;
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
    }
#endif

    // 4.8. Backward moment chain (level by level, CSR gather)
#if !RT_SKIP_CHAIN
    if (compact) {
        for (int level=max_deg; level>=1; level--) {
            const int stop = bwd_off[level];
            for (int j=bwd_off[level-1]+tid; j<stop; j+=bdim) {
                const int2 v = __ldg(((const int2*)bwd_packed)+j);
                const int4 e = make_int4(v.x&1023,(v.x>>10)&1023,v.y,v.x>>20);
                atomicAdd(&s_dmom[e.w], s_dmom[e.x] * (CoordType)e.z * s_mom[e.y]);
            }
            __syncthreads();
        }
    } else {
        for (int level=max_deg; level>=1; level--) {
            for (int m=tid; m<alpha_moments_count; m+=bdim) {
                if (d_deg[m] != level)
                    continue;
                CoordType val = s_dmom[m];
                const int jstart = bwd_off[m];
                const int jend = bwd_off[m+1];
                int j = jstart;
                for (; j+1<jend; j+=2) {
                    const int4 e0 = __ldg(&bwd_packed[j]);
                    const int4 e1 = __ldg(&bwd_packed[j+1]);
                    val += s_dmom[e0.x] * (CoordType)e0.y * s_mom[e0.z]
                           + s_dmom[e1.x] * (CoordType)e1.y * s_mom[e1.z];
                }
                if (j < jend) {
                    const int4 e0 = __ldg(&bwd_packed[j]);
                    val += s_dmom[e0.x] * (CoordType)e0.y * s_mom[e0.z];
                }
                s_dmom[m] = val;
            }
            __syncthreads();
        }
    }
#endif

    // 4.9. Forces and virial
#if !RT_SKIP_FORCE
    for (int n=warp; n<snumneigh; n+=nwarps) {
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
            type_outer = types[sfirstneigh[n]];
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
                    const CoordType cf = c_mu[xi] * scaling;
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
            const int neigh_idx = sfirstneigh[n];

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




};  // namespace : mtpr_rt
};  // namespace : ai2pot


#endif
