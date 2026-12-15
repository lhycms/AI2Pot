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

#ifndef AI2POT_NEP_RT_KERNELS_CUH
#define AI2POT_NEP_RT_KERNELS_CUH
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <stdio.h>
#include <type_traits>


namespace ai2pot {
namespace nep_rt {

// 1. Compile-time limits (same architecture limits as descriptor/nep).
constexpr int RT_CHEB_MAX = 20;
constexpr int RT_L_MAX = 4;
constexpr int RT_NB_MAX = 24;          // sum_{l=1..4} (2l+1)
constexpr int RT_MAX_RAD_BASIS = 20;
constexpr int RT_MAX_ANG_BASIS = 12;
constexpr int RT_BLOCK_SIZE = 256;
constexpr int RT_MIN_BLOCKS = 4;
// Capacity per tile. Additional tiles reuse the same shared memory.
constexpr int RT_CACHE_NEIGHBORS = 64;

// Phase-disable macros are for profiling only; keep all phases enabled by default.
#ifndef RT_SKIP_ENERGY
#define RT_SKIP_ENERGY 0
#endif
#ifndef RT_SKIP_FORCE
#define RT_SKIP_FORCE 0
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

// 3 + 5 + 7 + 9 (identical to descriptor/nep: nep_utilities.cuh)
static __device__ __constant__ double RT_C3B[RT_NB_MAX] = {
    0.238732414637843, 0.119366207318922, 0.119366207318922, 0.099471839432435,
    0.596831036594608, 0.596831036594608, 0.149207759148652, 0.149207759148652,
    0.139260575205408, 0.104445431404056, 0.104445431404056, 1.044454314040563,
    1.044454314040563, 0.174075719006761, 0.174075719006761, 0.011190581936149,
    0.223811638722978, 0.223811638722978, 0.111905819361489, 0.111905819361489,
    1.566681471060845, 1.566681471060845, 0.195835183882606, 0.195835183882606};


// 2. Radial basis (identical to descriptor/nep: nep_basis.cuh)
template <typename CoordType>
static __device__ __forceinline__
void rt_nep_switch(CoordType& val,
                   CoordType& der2r,
                   CoordType rmax,
                   CoordType distance_ij)
{
    const CoordType pi = (CoordType)3.14159265358979323846;
    CoordType uu = pi * distance_ij / rmax;

    if (distance_ij <= rmax) {
        val = (CoordType)0.5 * ((CoordType)1.0 + cos(uu));
        der2r = -(CoordType)0.5 * sin(uu) * pi / rmax;
    } else {
        val = (CoordType)0.0;
        der2r = (CoordType)0.0;
    }
}


// 3. Angular basis Blm (identical to descriptor/nep: nep_utilities.cuh)
template <typename CoordType>
static __device__ __forceinline__
void rt_nep_decode_lm(int rem, int& l, int& mp)
{
    // The supported l=1..4 groups start at indices 0, 3, 8 and 15.
    l = 1 + (rem >= 3) + (rem >= 8) + (rem >= 15);
    mp = rem - (l*l - 1);
}


template <typename CoordType>
static __device__ __forceinline__
void rt_nep_blm_val(CoordType* blm_ptr,
                    int l,
                    int mp,
                    const CoordType* rc,
                    CoordType distance_ij)
{
    switch(l) {
        case 1:
            switch(mp) {
                case 0: (*blm_ptr) = rc[2]; break;
                case 1: (*blm_ptr) = rc[0]; break;
                case 2: (*blm_ptr) = rc[1]; break;
            }
            break;
        case 2:
            switch(mp) {
                case 0: (*blm_ptr) = 3*rc[2]*rc[2] - distance_ij*distance_ij; break;
                case 1: (*blm_ptr) = rc[0] * rc[2]; break;
                case 2: (*blm_ptr) = rc[1] * rc[2]; break;
                case 3: (*blm_ptr) = rc[0]*rc[0] - rc[1]*rc[1]; break;
                case 4: (*blm_ptr) = 2*rc[0]*rc[1]; break;
            }
            break;
        case 3:
            switch(mp) {
                case 0: (*blm_ptr) = (5*rc[2]*rc[2] - 3*distance_ij*distance_ij) * rc[2]; break;
                case 1: (*blm_ptr) = (5*rc[2]*rc[2] - distance_ij*distance_ij) * rc[0]; break;
                case 2: (*blm_ptr) = (5*rc[2]*rc[2] - distance_ij*distance_ij) * rc[1]; break;
                case 3: (*blm_ptr) = (rc[0]*rc[0] - rc[1]*rc[1]) * rc[2]; break;
                case 4: (*blm_ptr) = 2*rc[0]*rc[1]*rc[2]; break;
                case 5: (*blm_ptr) = (rc[0]*rc[0] - 3*rc[1]*rc[1]) * rc[0]; break;
                case 6: (*blm_ptr) = (3*rc[0]*rc[0] - rc[1]*rc[1]) * rc[1]; break;
            }
            break;
        case 4:
            switch(mp) {
                case 0:
                    (*blm_ptr) = (35*rc[2]*rc[2] - 30*distance_ij*distance_ij)*rc[2]*rc[2]
                                 + 3*distance_ij*distance_ij*distance_ij*distance_ij;
                    break;
                case 1: (*blm_ptr) = (7*rc[2]*rc[2] - 3*distance_ij*distance_ij) * rc[0]*rc[2]; break;
                case 2: (*blm_ptr) = (7*rc[2]*rc[2] - 3*distance_ij*distance_ij) * rc[1]*rc[2]; break;
                case 3:
                    (*blm_ptr) = (7*rc[2]*rc[2] - distance_ij*distance_ij)
                                 * (rc[0]*rc[0] - rc[1]*rc[1]);
                    break;
                case 4:
                    (*blm_ptr) = (7*rc[2]*rc[2] - distance_ij*distance_ij) * 2 * rc[0] * rc[1];
                    break;
                case 5: (*blm_ptr) = (rc[0]*rc[0] - 3*rc[1]*rc[1]) * rc[0] * rc[2]; break;
                case 6: (*blm_ptr) = (3*rc[0]*rc[0] - rc[1]*rc[1]) * rc[1] * rc[2]; break;
                case 7:
                    (*blm_ptr) = (rc[0]*rc[0] - rc[1]*rc[1]) * (rc[0]*rc[0] - rc[1]*rc[1])
                                 - 4*rc[0]*rc[0]*rc[1]*rc[1];
                    break;
                case 8: (*blm_ptr) = 4*(rc[0]*rc[0] - rc[1]*rc[1]) * rc[0] * rc[1]; break;
            }
            break;
    }
}


// Spatial derivatives of degree l are linear combinations of harmonics
// of degree l-1. Each row encodes (index, multiplier) pairs for dx, dy,
// dz and the optional second terms of dx and dy. For l=1 use B00=1.
// Store in device read-only memory because lanes read different rows.
struct alignas(16) HarmonicGradient {
    char2 x, y, z, x2, y2;
};

static __device__ const HarmonicGradient gradients[RT_NB_MAX] = {
    {{ 0,  0}, { 0,  0}, { 0,  1}, { 0,  0}, { 0,  0}},
    {{ 0,  1}, { 0,  0}, { 0,  0}, { 0,  0}, { 0,  0}},
    {{ 0,  0}, { 0,  1}, { 0,  0}, { 0,  0}, { 0,  0}},
    {{ 1, -2}, { 2, -2}, { 0,  4}, { 0,  0}, { 0,  0}},
    {{ 0,  1}, { 0,  0}, { 1,  1}, { 0,  0}, { 0,  0}},
    {{ 0,  0}, { 0,  1}, { 2,  1}, { 0,  0}, { 0,  0}},
    {{ 1,  2}, { 2, -2}, { 0,  0}, { 0,  0}, { 0,  0}},
    {{ 2,  2}, { 1,  2}, { 0,  0}, { 0,  0}, { 0,  0}},
    {{ 4, -6}, { 5, -6}, { 3,  3}, { 0,  0}, { 0,  0}},
    {{ 3,  2}, { 7, -1}, { 4,  8}, { 6, -1}, { 0,  0}},
    {{ 7, -1}, { 3,  2}, { 5,  8}, { 0,  0}, { 6,  1}},
    {{ 4,  2}, { 5, -2}, { 6,  1}, { 0,  0}, { 0,  0}},
    {{ 5,  2}, { 4,  2}, { 7,  1}, { 0,  0}, { 0,  0}},
    {{ 6,  3}, { 7, -3}, { 0,  0}, { 0,  0}, { 0,  0}},
    {{ 7,  3}, { 6,  3}, { 0,  0}, { 0,  0}, { 0,  0}},
    {{ 9,-12}, {10,-12}, { 8, 16}, { 0,  0}, { 0,  0}},
    {{ 8,  2}, {12, -3}, { 9,  3}, {11, -3}, { 0,  0}},
    {{12, -3}, { 8,  2}, {10,  3}, { 0,  0}, {11,  3}},
    {{ 9,  3}, {10, -3}, {11, 12}, {13, -1}, {14, -1}},
    {{10,  3}, { 9,  3}, {12, 12}, {14, -1}, {13,  1}},
    {{11,  3}, {12, -3}, {13,  1}, { 0,  0}, { 0,  0}},
    {{12,  3}, {11,  3}, {14,  1}, { 0,  0}, { 0,  0}},
    {{13,  4}, {14, -4}, { 0,  0}, { 0,  0}, { 0,  0}},
    {{14,  4}, {13,  4}, { 0,  0}, { 0,  0}, { 0,  0}},
};

template<class T>
static __device__ __forceinline__ T rt_gradient_term(const T* B, char2 term, int l)
{
    return (l == 1 ? T(1) : B[(int)term.x]) * T(term.y);
}

// 4. tanh matching the reference NEP kernel (safe_tanh_val)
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


// 5. ZBL short-range correction (same definition as descriptor/correction)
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


// 5.1. One coefficient row per thread. Accumulate its value and radial
// derivative together without storing intermediate Chebyshev polynomials.
template <typename CoordType>
static __device__ __forceinline__
void rt_nep_sd_channel(CoordType& sum,
                       CoordType& deriv,
                       const CoordType* coeff,
                       int cheb,
                       CoordType rmax,
                       CoordType distance_ij)
{
    CoordType ratio = distance_ij / rmax - (CoordType)1.0;
    CoordType uu = (CoordType)2.0 * ratio * ratio - (CoordType)1.0;
    CoordType uu_coeff = (CoordType)4.0 / rmax * ratio;
    CoordType sw = (CoordType)0.0;
    CoordType dsw = (CoordType)0.0;
    rt_nep_switch<CoordType>(sw, dsw, rmax, distance_ij);
    const CoordType half = (CoordType)0.5;
    const CoordType uc_half = uu_coeff * half;

    CoordType T0 = (CoordType)1.0;
    CoordType dT0 = (CoordType)0.0;
    if (cheb > 0) {
        CoordType v0 = (T0 + (CoordType)1.0) * half;
        CoordType dv0 = uc_half * dT0;
        CoordType val = sw * v0;
        CoordType der = dsw * v0 + sw * dv0;
        sum += coeff[0] * val;
        deriv += coeff[0] * der;
    }
    if (cheb > 1) {
        CoordType T1 = uu;
        CoordType dT1 = (CoordType)1.0;
        CoordType v1 = (T1 + (CoordType)1.0) * half;
        CoordType dv1 = uc_half * dT1;
        CoordType val = sw * v1;
        CoordType der = dsw * v1 + sw * dv1;
        sum += coeff[1] * val;
        deriv += coeff[1] * der;
        for (int ii=2; ii<cheb; ii++) {
            CoordType Tn = (CoordType)2.0 * uu * T1 - T0;
            CoordType dTn = (CoordType)2.0 * T1 + (CoordType)2.0 * uu * dT1 - dT0;
            CoordType vn = (Tn + (CoordType)1.0) * half;
            CoordType dvn = uc_half * dTn;
            val = sw * vn;
            der = dsw * vn + sw * dvn;
            sum += coeff[ii] * val;
            deriv += coeff[ii] * der;
            T0 = T1;
            dT0 = dT1;
            T1 = Tn;
            dT1 = dTn;
        }
    }
}


// 6. EF/EFV kernel: one CUDA block per atom
template <typename CoordType, bool WITH_VIRIAL, int CHEB_SIZE>
__global__ __launch_bounds__(RT_BLOCK_SIZE, RT_MIN_BLOCKS)
void find_efv_nep_rt_kernel(
    CoordType* betot_ptr,
    CoordType (*bforce)[3],
    CoordType* bvirial,
    int chebyshev_size,
    int n_radial_basis,
    int n_angular_basis,
    int l_max,
    int num_neurons,
    const CoordType* coeffs,
    const CoordType* w0,
    const CoordType* b0,
    const CoordType* w1,
    const CoordType* type_bias,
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
    int ncache,
    int nghost,
    CoordType rmax_radial,
    CoordType rmax_angular,
    const CoordType* q_scaler,
    CoordType zbl_rmax,
    CoordType zbl_typewise_factor,
    const CoordType* zbl_cks,
    const CoordType* zbl_dks)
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

    const int cheb = (CHEB_SIZE > 0) ? CHEB_SIZE : chebyshev_size;
    const int nB = l_max * l_max + 2 * l_max;
    const int num_desc = n_radial_basis + n_angular_basis * l_max;
    const int num_S = n_angular_basis * nB;
    const int type_pair_stride = (n_radial_basis + n_angular_basis) * cheb;

    // 6.1. Shared memory layout
    CoordType* s_dod = (CoordType*)smem_raw;
    CoordType* s_ddod = s_dod + num_desc;
    CoordType* s_mom = s_ddod + num_desc;
    CoordType* s_dmom = s_mom + num_S;
    CoordType* s_Srad = s_dmom + num_S;
    CoordType* s_Drad = s_Srad + (size_t)ncache * n_radial_basis;
    CoordType* s_Sang = s_Drad + (size_t)ncache * n_radial_basis;
    CoordType* s_Dang = s_Sang + (size_t)ncache * n_angular_basis;
    CoordType* s_B = s_Dang + (size_t)ncache * n_angular_basis;
    // Borrow the unused inverse power l=0 for one padding slot per
    // harmonic row. The odd stride avoids 8-way conflicts for l_max=4.
    CoordType* s_invpow = s_B + (size_t)ncache * (nB+1);
    CoordType* s_vec = s_invpow + (size_t)ncache * l_max;
    CoordType* s_dist = s_vec + (size_t)ncache * 3;
    CoordType* s_red = s_dist + ncache;
    CoordType* s_h = s_red + nwarps;
    CoordType* s_act = s_h + num_neurons;
    CoordType* s_fcenter = s_act + num_neurons;
    CoordType* s_virial = s_fcenter + 3;

    // 6.2. Atom and neighbor list
    const int center = bilist[istruct * natoms_pad + ii];
    const int snumneigh = bnumneigh[istruct * natoms_pad + center];
    const int* sfirstneigh = bfirstneigh
                             + (istruct * natoms_pad + center) * umax_num_neigh_atoms;
    const CoordType (*srcs)[3] = brcs
                                 + (istruct * natoms_pad + center) * umax_num_neigh_atoms;
    const int* types = btypes + istruct * (natoms_pad + nghost);
    const int type_central = types[center];
    CoordType (*force)[3] = &bforce[istruct * (natoms_pad + nghost)];

    // 6.3. Init shared memory
#if !RT_SKIP_INIT
    for (int i=tid; i<num_desc; i+=bdim) {
        s_dod[i] = (CoordType)0.0;
        s_ddod[i] = (CoordType)0.0;
    }
    for (int i=tid; i<num_S; i+=bdim) {
        s_mom[i] = (CoordType)0.0;
        s_dmom[i] = (CoordType)0.0;
    }
    if (tid < 3)
        s_fcenter[tid] = (CoordType)0.0;
    if (WITH_VIRIAL) {
        for (int v=tid; v<9; v+=bdim)
            s_virial[v] = (CoordType)0.0;
    }
#endif
    __syncthreads();

    // 6.4. ZBL short-range correction (fused; same definition as correction)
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

    // 6.5. Fill a tile, then accumulate each descriptor with a single
    // writer. Rows longer than the cache use the same parallel channels.
    auto fill_tile = [&](int start, int ncache_n) {
        for (int n=tid; n<ncache_n; n+=bdim) {
            const CoordType v0 = srcs[start+n][0];
            const CoordType v1 = srcs[start+n][1];
            const CoordType v2 = srcs[start+n][2];
            const CoordType dist = sqrt(v0*v0 + v1*v1 + v2*v2);
            s_vec[n*3 + 0] = v0;
            s_vec[n*3 + 1] = v1;
            s_vec[n*3 + 2] = v2;
            s_dist[n] = dist;

            if ((nB > 0) && (dist <= rmax_radial) && (dist <= rmax_angular)) {
                CoordType vec[3] = {v0, v1, v2};
                // Resolve the polynomial switches at compile time.
                #pragma unroll
                for (int l=1; l<=RT_L_MAX; ++l) {
                    if (l <= l_max) {
                        #pragma unroll
                        for (int mp=0; mp<=2*l; ++mp) {
                            CoordType B = 0;
                            rt_nep_blm_val(&B, l, mp, vec, dist);
                            s_B[n*(nB+1) + (l*l - 1) + mp] = B;
                        }
                    }
                }
                CoordType invd = (CoordType)1.0 / dist;
                CoordType acc = invd;
                for (int l=1; l<=l_max; l++) {
                    s_invpow[n*l_max + l-1] = acc;
                    acc *= invd;
                }
            } else {
                for (int rem=0; rem<nB; rem++)
                    s_B[n*(nB+1) + rem] = (CoordType)0.0;
                for (int l=1; l<=l_max; l++)
                    s_invpow[n*l_max + l-1] = (CoordType)0.0;
            }
        }
        __syncthreads();

        // Each thread accumulates one basis channel in registers. Use the same
        // cached distance for cutoff decisions in the forward and force paths.
        const int channels = n_radial_basis + n_angular_basis;
        for (int k=tid; k<ncache_n*channels; k+=bdim) {
            const int n = k / channels;
            const int mu = k - n * channels;
            const bool radial = mu < n_radial_basis;
            const CoordType dist = s_dist[n];
            CoordType sum = 0, deriv = 0;
            if (dist <= rmax_radial && (radial || (nB && dist <= rmax_angular))) {
                const int outer = types[sfirstneigh[start+n]];
                const CoordType* row = coeffs + (type_central * ntypes + outer)
                                        * type_pair_stride + mu * cheb;
                rt_nep_sd_channel(sum, deriv, row, cheb,
                                  radial ? rmax_radial : rmax_angular, dist);
            }
            if (radial) {
                s_Srad[n*n_radial_basis + mu] = sum;
                s_Drad[n*n_radial_basis + mu] = deriv;
            } else {
                const int i = n*n_angular_basis + mu - n_radial_basis;
                s_Sang[i] = sum;
                s_Dang[i] = deriv;
            }
        }
        __syncthreads();
    };

    int start = 0;
    int ncache_n = min(snumneigh, ncache);
    for (;;) {
        fill_tile(start, ncache_n);
#if !RT_SKIP_ENERGY
        if (ncache_n > 0) {
            for (int mu=tid; mu<n_radial_basis; mu+=bdim) {
                CoordType acc = (CoordType)0.0;
                // Out-of-cutoff channels were zeroed when the cache was filled.
                for (int n=0; n<ncache_n; n++)
                    acc += s_Srad[n*n_radial_basis + mu];
                s_dod[mu] += acc;
            }
        }
        if ((ncache_n > 0) && (nB > 0)) {
            for (int c=tid; c<num_S; c+=bdim) {
                const int mu = c / nB;
                const int rem = c - mu * nB;
                int l;
                int mp;
                rt_nep_decode_lm<CoordType>(rem, l, mp);
                CoordType acc = (CoordType)0.0;
                for (int n=0; n<ncache_n; n++)
                    acc += s_Sang[n*n_angular_basis + mu]
                           * s_B[n*(nB+1) + rem]
                           * s_invpow[n*l_max + l-1];
                s_mom[c] += acc;
            }
        }
#endif
        __syncthreads();
        if (start + ncache_n == snumneigh)
            break;
        start += ncache_n;
        ncache_n = min(ncache, snumneigh - start);
    }

    // 6.6. Angular times: descriptor q_{mu,l} = sum_mp C3B (2 - delta_mp0) S^2
#if !RT_SKIP_ENERGY
    if (nB > 0) {
        for (int t=tid; t<n_angular_basis*l_max; t+=bdim) {
            const int mu = t / l_max;
            const int l = t - mu * l_max + 1;
            const int rem0 = l * l - 1;
            CoordType acc = (CoordType)0.0;
            for (int mp=0; mp<2*l+1; mp++) {
                const int rem = rem0 + mp;
                const CoordType mom = s_mom[mu*nB + rem];
                const CoordType fac = (mp == 0) ? (CoordType)1.0 : (CoordType)2.0;
                acc += fac * (CoordType)RT_C3B[rem] * mom * mom;
            }
            s_dod[n_radial_basis + t] = acc;
        }
    }
#endif
    __syncthreads();

    // 6.7. NN energy and seed of the reverse chain
    const CoordType* w0_tc = w0 + (size_t)type_central * num_neurons * num_desc;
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
            for (int k=lane; k<num_desc; k+=32) {
                const CoordType x = s_dod[k] / q_scaler[k];
                #pragma unroll
                for (int j=0; j<tile; ++j)
                    if (p+j < num_neurons)
                        dot[j] += w0_tc[(size_t)(p+j) * num_desc + k] * x;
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

        // Reverse seeds: dE/ddod[k] = sum_p w1[p] (1 - h_p^2) w0[p,k] / q_k
        for (int k=tid; k<num_desc; k+=bdim) {
            CoordType acc = (CoordType)0.0;
            #pragma unroll 4
            for (int p=0; p<num_neurons; p++)
                acc += s_act[p] * w0_tc[(size_t)p * num_desc + k];
            s_ddod[k] = acc / q_scaler[k];
        }
        __syncthreads();
    }
#endif

    // 6.8. Reverse seeds of the angular times
    if (nB > 0) {
        for (int c=tid; c<num_S; c+=bdim) {
            const int mu = c / nB;
            const int rem = c - mu * nB;
            int l;
            int mp;
            rt_nep_decode_lm<CoordType>(rem, l, mp);
            const int qi = mu * l_max + (l - 1);
            const CoordType fac = (mp == 0) ? (CoordType)2.0 : (CoordType)4.0;
            s_dmom[c] = s_ddod[n_radial_basis + qi] * fac
                        * (CoordType)RT_C3B[rem] * s_mom[c];
        }
    }
    __syncthreads();

    // 6.9. Forces and virial (one warp per neighbor)
#if !RT_SKIP_FORCE
    // Keep the last forward tile and rebuild only earlier ones.
    for (;;) {
        for (int n=warp; n<ncache_n; n+=nwarps) {
            const CoordType v0 = s_vec[3*n];
            const CoordType v1 = s_vec[3*n+1];
            const CoordType v2 = s_vec[3*n+2];
            const CoordType dist = s_dist[n];
            if (dist > rmax_radial)
                continue;

            const CoordType inv_dist = (CoordType)1.0 / dist;
            CoordType f0 = (CoordType)0.0;
            CoordType f1 = (CoordType)0.0;
            CoordType f2 = (CoordType)0.0;

            if (lane < n_radial_basis) {
                const CoordType wgt = s_ddod[lane]
                                      * s_Drad[n*n_radial_basis + lane]
                                      * inv_dist;
                f0 += wgt * v0;
                f1 += wgt * v1;
                f2 += wgt * v2;
            }

            if ((nB > 0) && (dist <= rmax_angular) && (lane < nB)) {
                int l, mp;
                rt_nep_decode_lm<CoordType>(lane, l, mp);
                const CoordType* row = s_B + n*(nB+1);
                const CoordType B = row[lane];
                const HarmonicGradient g = gradients[lane];
                const CoordType B_ders[3] = {
                    rt_gradient_term(row,g.x,l) + rt_gradient_term(row,g.x2,l),
                    rt_gradient_term(row,g.y,l) + rt_gradient_term(row,g.y2,l),
                    rt_gradient_term(row,g.z,l)
                };

                const CoordType C = s_invpow[n*l_max + l-1];
                // B, grad(B) and C are independent of the angular channel.
                CoordType sum = 0, deriv = 0;
                #pragma unroll 4
                for (int mu=0; mu<n_angular_basis; mu++) {
                    const CoordType wgt = s_dmom[mu*nB + lane];
                    sum += wgt * s_Sang[n*n_angular_basis + mu];
                    deriv += wgt * s_Dang[n*n_angular_basis + mu];
                }
                const CoordType along = B * C * inv_dist
                                        * (deriv - (CoordType)l * inv_dist * sum);
                const CoordType scale = C * sum;
                f0 += v0 * along + scale * B_ders[0];
                f1 += v1 * along + scale * B_ders[1];
                f2 += v2 * along + scale * B_ders[2];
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
                    atomicAdd(&s_virial[0], -f0 * v0);
                    atomicAdd(&s_virial[1], -f0 * v1);
                    atomicAdd(&s_virial[2], -f0 * v2);
                    atomicAdd(&s_virial[3], -f1 * v0);
                    atomicAdd(&s_virial[4], -f1 * v1);
                    atomicAdd(&s_virial[5], -f1 * v2);
                    atomicAdd(&s_virial[6], -f2 * v0);
                    atomicAdd(&s_virial[7], -f2 * v1);
                    atomicAdd(&s_virial[8], -f2 * v2);
                }
            }
        }
        if (start == 0)
            break;
        __syncthreads();
        start -= ncache;
        ncache_n = ncache;
        fill_tile(start, ncache_n);
    }
#endif

    // 6.10. Flush center force and virial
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


};  // namespace : nep_rt
};  // namespace : ai2pot


#endif
