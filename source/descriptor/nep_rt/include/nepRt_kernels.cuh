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
// Cached neighbors per atom: S/D sums, Blm values, inverse powers and the
// neighbour vector are precomputed once in shared memory. Neighbours beyond
// this capacity fall back to the on-the-fly path.
constexpr int RT_CACHE_NEIGHBORS = 64;
// Per-warp scratch: chebyshev values/derivatives (radial+angular) followed by
// the per-neighbor radial/angular sums S = sum_xi coeff*A and
// D = sum_xi coeff*dA/dr. The S/D factorization removes the mu/xi inner loops
// from the angular forward and force phases.
constexpr int RT_SRAD_OFF = 4 * RT_CHEB_MAX;
constexpr int RT_DRAD_OFF = RT_SRAD_OFF + RT_MAX_RAD_BASIS;
constexpr int RT_SANG_OFF = RT_DRAD_OFF + RT_MAX_RAD_BASIS;
constexpr int RT_DANG_OFF = RT_SANG_OFF + RT_MAX_ANG_BASIS;
constexpr int RT_CHEB_SLOTS = RT_DANG_OFF + RT_MAX_ANG_BASIS;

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


template <typename CoordType>
static __device__ __forceinline__
void rt_nep_rq_chebyshev(CoordType* vals,
                         CoordType* ders2r,
                         int chebyshev_size,
                         CoordType rmax,
                         CoordType distance_ij)
{
    // Written directly to the (shared-memory) output slots; no local arrays,
    // which previously put ~160 B of scratch on every thread's stack.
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
    if (chebyshev_size > 0) {
        CoordType v0 = (T0 + (CoordType)1.0) * half;
        CoordType dv0 = uc_half * dT0;
        vals[0] = sw * v0;
        ders2r[0] = dsw * v0 + sw * dv0;
    }
    if (chebyshev_size > 1) {
        CoordType T1 = uu;
        CoordType dT1 = (CoordType)1.0;
        CoordType v1 = (T1 + (CoordType)1.0) * half;
        CoordType dv1 = uc_half * dT1;
        vals[1] = sw * v1;
        ders2r[1] = dsw * v1 + sw * dv1;
        for (int ii=2; ii<chebyshev_size; ii++) {
            CoordType Tn = (CoordType)2.0 * uu * T1 - T0;
            CoordType dTn = (CoordType)2.0 * T1 + (CoordType)2.0 * uu * dT1 - dT0;
            CoordType vn = (Tn + (CoordType)1.0) * half;
            CoordType dvn = uc_half * dTn;
            vals[ii] = sw * vn;
            ders2r[ii] = dsw * vn + sw * dvn;
            T0 = T1;
            dT0 = dT1;
            T1 = Tn;
            dT1 = dTn;
        }
    }
}


// 3. Angular basis Blm (identical to descriptor/nep: nep_utilities.cuh)
template <typename CoordType>
static __device__ __forceinline__
void rt_nep_decode_lm(int rem, int& l, int& mp)
{
    int r = rem;
    l = 1;
    int cnt = 3;
    while (r >= cnt) {
        r -= cnt;
        l += 1;
        cnt += 2;
    }
    mp = r;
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


template <typename CoordType>
static __device__ __forceinline__
void rt_nep_blm_der2xyz(CoordType* blm_der2xyz,
                        int l,
                        int mp,
                        const CoordType* rc,
                        CoordType distance_ij)
{
    switch(l) {
        case 1:
            switch(mp) {
                case 0: blm_der2xyz[0] = 0.0; blm_der2xyz[1] = 0.0; blm_der2xyz[2] = 1.0; break;
                case 1: blm_der2xyz[0] = 1.0; blm_der2xyz[1] = 0.0; blm_der2xyz[2] = 0.0; break;
                case 2: blm_der2xyz[0] = 0.0; blm_der2xyz[1] = 1.0; blm_der2xyz[2] = 0.0; break;
            }
            break;
        case 2:
            switch(mp) {
                case 0:
                    blm_der2xyz[0] = -2*rc[0]; blm_der2xyz[1] = -2*rc[1];
                    blm_der2xyz[2] = 4*rc[2];
                    break;
                case 1: blm_der2xyz[0] = rc[2]; blm_der2xyz[1] = 0.0; blm_der2xyz[2] = rc[0]; break;
                case 2: blm_der2xyz[0] = 0.0; blm_der2xyz[1] = rc[2]; blm_der2xyz[2] = rc[1]; break;
                case 3: blm_der2xyz[0] = 2*rc[0]; blm_der2xyz[1] = -2*rc[1]; blm_der2xyz[2] = 0.0; break;
                case 4: blm_der2xyz[0] = 2*rc[1]; blm_der2xyz[1] = 2*rc[0]; blm_der2xyz[2] = 0.0; break;
            }
            break;
        case 3:
            switch(mp) {
                case 0:
                    blm_der2xyz[0] = -6*rc[0]*rc[2];
                    blm_der2xyz[1] = -6*rc[1]*rc[2];
                    blm_der2xyz[2] = 9*rc[2]*rc[2] - 3*distance_ij*distance_ij;
                    break;
                case 1:
                    blm_der2xyz[0] = -2*rc[0]*rc[0] + 5*rc[2]*rc[2] - distance_ij*distance_ij;
                    blm_der2xyz[1] = -2*rc[0]*rc[1];
                    blm_der2xyz[2] = 8*rc[0]*rc[2];
                    break;
                case 2:
                    blm_der2xyz[0] = -2*rc[0]*rc[1];
                    blm_der2xyz[1] = -2*rc[1]*rc[1] + 5*rc[2]*rc[2] - distance_ij*distance_ij;
                    blm_der2xyz[2] = 8*rc[1]*rc[2];
                    break;
                case 3:
                    blm_der2xyz[0] = 2*rc[0]*rc[2];
                    blm_der2xyz[1] = -2*rc[1]*rc[2];
                    blm_der2xyz[2] = rc[0]*rc[0] - rc[1]*rc[1];
                    break;
                case 4:
                    blm_der2xyz[0] = 2*rc[1]*rc[2];
                    blm_der2xyz[1] = 2*rc[0]*rc[2];
                    blm_der2xyz[2] = 2*rc[0]*rc[1];
                    break;
                case 5:
                    blm_der2xyz[0] = 3*rc[0]*rc[0] - 3*rc[1]*rc[1];
                    blm_der2xyz[1] = -6*rc[0]*rc[1];
                    blm_der2xyz[2] = 0.0;
                    break;
                case 6:
                    blm_der2xyz[0] = 6*rc[0]*rc[1];
                    blm_der2xyz[1] = 3*rc[0]*rc[0] - 3*rc[1]*rc[1];
                    blm_der2xyz[2] = 0.0;
                    break;
            }
            break;
        case 4:
            switch(mp) {
                case 0:
                    blm_der2xyz[0] = -60*rc[0]*rc[2]*rc[2] + 12*distance_ij*distance_ij*rc[0];
                    blm_der2xyz[1] = -60*rc[1]*rc[2]*rc[2] + 12*distance_ij*distance_ij*rc[1];
                    blm_der2xyz[2] = 80*rc[2]*rc[2]*rc[2] - 48*distance_ij*distance_ij*rc[2];
                    break;
                case 1:
                    blm_der2xyz[0] = -6*rc[0]*rc[0]*rc[2] + 7*rc[2]*rc[2]*rc[2]
                                     - 3*distance_ij*distance_ij*rc[2];
                    blm_der2xyz[1] = -6*rc[0]*rc[1]*rc[2];
                    blm_der2xyz[2] = 15*rc[0]*rc[2]*rc[2] - 3*distance_ij*distance_ij*rc[0];
                    break;
                case 2:
                    blm_der2xyz[0] = -6*rc[0]*rc[1]*rc[2];
                    blm_der2xyz[1] = -6*rc[1]*rc[1]*rc[2] + 7*rc[2]*rc[2]*rc[2]
                                     - 3*distance_ij*distance_ij*rc[2];
                    blm_der2xyz[2] = 15*rc[1]*rc[2]*rc[2] - 3*distance_ij*distance_ij*rc[1];
                    break;
                case 3:
                    blm_der2xyz[0] = -2*rc[0]*rc[0]*rc[0] + 2*rc[0]*rc[1]*rc[1]
                                     + 14*rc[0]*rc[2]*rc[2] - 2*distance_ij*distance_ij*rc[0];
                    blm_der2xyz[1] = -2*rc[0]*rc[0]*rc[1] + 2*rc[1]*rc[1]*rc[1]
                                     - 14*rc[1]*rc[2]*rc[2] + 2*distance_ij*distance_ij*rc[1];
                    blm_der2xyz[2] = 12*rc[2] * (rc[0]*rc[0] - rc[1]*rc[1]);
                    break;
                case 4:
                    blm_der2xyz[0] = -4*rc[0]*rc[0]*rc[1] + 14*rc[1]*rc[2]*rc[2]
                                     - 2*distance_ij*distance_ij*rc[1];
                    blm_der2xyz[1] = -4*rc[0]*rc[1]*rc[1] + 14*rc[0]*rc[2]*rc[2]
                                     - 2*distance_ij*distance_ij*rc[0];
                    blm_der2xyz[2] = 24*rc[0]*rc[1]*rc[2];
                    break;
                case 5:
                    blm_der2xyz[0] = 3*rc[0]*rc[0]*rc[2] - 3*rc[1]*rc[1]*rc[2];
                    blm_der2xyz[1] = -6*rc[0]*rc[1]*rc[2];
                    blm_der2xyz[2] = (rc[0]*rc[0] - 3*rc[1]*rc[1]) * rc[0];
                    break;
                case 6:
                    blm_der2xyz[0] = 6*rc[0]*rc[1]*rc[2];
                    blm_der2xyz[1] = 3*rc[0]*rc[0]*rc[2] - 3*rc[1]*rc[1]*rc[2];
                    blm_der2xyz[2] = (3*rc[0]*rc[0] - rc[1]*rc[1]) * rc[1];
                    break;
                case 7:
                    blm_der2xyz[0] = 4*rc[0]*rc[0]*rc[0] - 12*rc[0]*rc[1]*rc[1];
                    blm_der2xyz[1] = 4*rc[1]*rc[1]*rc[1] - 12*rc[0]*rc[0]*rc[1];
                    blm_der2xyz[2] = 0.0;
                    break;
                case 8:
                    blm_der2xyz[0] = 12*rc[0]*rc[0]*rc[1] - 4*rc[1]*rc[1]*rc[1];
                    blm_der2xyz[1] = 4*rc[0]*rc[0]*rc[0] - 12*rc[0]*rc[1]*rc[1];
                    blm_der2xyz[2] = 0.0;
                    break;
            }
            break;
    }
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


// 5.1. Per-neighbor S/D sums: S_mu = sum_xi coeff*A(xi),
//      D_mu = sum_xi coeff*dA/dr. Written directly to the shared cache row
//      (no local arrays / register pressure).
template <typename CoordType>
static __device__ __forceinline__
void rt_nep_sd_rows(CoordType* S_row,
                    CoordType* D_row,
                    const CoordType* coeff,
                    int nbas,
                    int cheb,
                    CoordType rmax,
                    CoordType distance_ij)
{
    for (int mu=0; mu<nbas; mu++) {
        S_row[mu] = (CoordType)0.0;
        D_row[mu] = (CoordType)0.0;
    }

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
        for (int mu=0; mu<nbas; mu++) {
            const CoordType cf = coeff[mu*cheb];
            S_row[mu] += cf * val;
            D_row[mu] += cf * der;
        }
    }
    if (cheb > 1) {
        CoordType T1 = uu;
        CoordType dT1 = (CoordType)1.0;
        CoordType v1 = (T1 + (CoordType)1.0) * half;
        CoordType dv1 = uc_half * dT1;
        CoordType val = sw * v1;
        CoordType der = dsw * v1 + sw * dv1;
        for (int mu=0; mu<nbas; mu++) {
            const CoordType cf = coeff[mu*cheb + 1];
            S_row[mu] += cf * val;
            D_row[mu] += cf * der;
        }
        for (int ii=2; ii<cheb; ii++) {
            CoordType Tn = (CoordType)2.0 * uu * T1 - T0;
            CoordType dTn = (CoordType)2.0 * T1 + (CoordType)2.0 * uu * dT1 - dT0;
            CoordType vn = (Tn + (CoordType)1.0) * half;
            CoordType dvn = uc_half * dTn;
            val = sw * vn;
            der = dsw * vn + sw * dvn;
            for (int mu=0; mu<nbas; mu++) {
                const CoordType cf = coeff[mu*cheb + ii];
                S_row[mu] += cf * val;
                D_row[mu] += cf * der;
            }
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
    CoordType* s_cheb = s_dmom + num_S;
    CoordType* s_Srad = s_cheb + nwarps * RT_CHEB_SLOTS;
    CoordType* s_Drad = s_Srad + (size_t)ncache * n_radial_basis;
    CoordType* s_Sang = s_Drad + (size_t)ncache * n_radial_basis;
    CoordType* s_Dang = s_Sang + (size_t)ncache * n_angular_basis;
    CoordType* s_B = s_Dang + (size_t)ncache * n_angular_basis;
    CoordType* s_invpow = s_B + (size_t)ncache * nB;
    CoordType* s_vec = s_invpow + (size_t)ncache * (l_max + 1);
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

    // 6.5a. Neighbour cache build (thread per cached neighbour):
    //       S/D radial+angular sums, Blm values, d^{-l} and the vector.
    const int ncache_n = min(snumneigh, ncache);
    for (int n=tid; n<ncache_n; n+=bdim) {
        const CoordType v0 = srcs[n][0];
        const CoordType v1 = srcs[n][1];
        const CoordType v2 = srcs[n][2];
        const CoordType dist = sqrt(v0*v0 + v1*v1 + v2*v2);
        s_vec[n*3 + 0] = v0;
        s_vec[n*3 + 1] = v1;
        s_vec[n*3 + 2] = v2;
        s_dist[n] = dist;

        const int type_outer = types[sfirstneigh[n]];
        const CoordType* rad_coeff = coeffs
            + (type_central * ntypes + type_outer) * type_pair_stride;
        const CoordType* ang_coeff = rad_coeff + n_radial_basis * cheb;

        if (dist <= rmax_radial) {
            rt_nep_sd_rows<CoordType>(s_Srad + n*n_radial_basis,
                                      s_Drad + n*n_radial_basis,
                                      rad_coeff,
                                      n_radial_basis, cheb,
                                      rmax_radial, dist);
        } else {
            for (int mu=0; mu<n_radial_basis; mu++) {
                s_Srad[n*n_radial_basis + mu] = (CoordType)0.0;
                s_Drad[n*n_radial_basis + mu] = (CoordType)0.0;
            }
        }

        if ((nB > 0) && (dist <= rmax_radial) && (dist <= rmax_angular)) {
            rt_nep_sd_rows<CoordType>(s_Sang + n*n_angular_basis,
                                      s_Dang + n*n_angular_basis,
                                      ang_coeff,
                                      n_angular_basis, cheb,
                                      rmax_angular, dist);
            CoordType vec[3] = {v0, v1, v2};
            for (int rem=0; rem<nB; rem++) {
                int l;
                int mp;
                rt_nep_decode_lm<CoordType>(rem, l, mp);
                CoordType B = (CoordType)0.0;
                rt_nep_blm_val<CoordType>(&B, l, mp, vec, dist);
                s_B[n*nB + rem] = B;
            }
            CoordType invd = (CoordType)1.0 / dist;
            CoordType acc = invd;
            for (int l=1; l<=l_max; l++) {
                s_invpow[n*(l_max+1) + l] = acc;
                acc *= invd;
            }
        } else {
            for (int mu=0; mu<n_angular_basis; mu++) {
                s_Sang[n*n_angular_basis + mu] = (CoordType)0.0;
                s_Dang[n*n_angular_basis + mu] = (CoordType)0.0;
            }
            for (int rem=0; rem<nB; rem++)
                s_B[n*nB + rem] = (CoordType)0.0;
            for (int l=1; l<=l_max; l++)
                s_invpow[n*(l_max+1) + l] = (CoordType)0.0;
        }
    }
    __syncthreads();

    // 6.5b. Descriptor forward
#if !RT_SKIP_ENERGY
    // Tail neighbours (> cache capacity) use the on-the-fly warp path.
    for (int n=ncache_n+warp; n<snumneigh; n+=nwarps) {
        const CoordType v0 = srcs[n][0];
        const CoordType v1 = srcs[n][1];
        const CoordType v2 = srcs[n][2];
        const CoordType dist = sqrt(v0*v0 + v1*v1 + v2*v2);
        if (dist > rmax_radial)
            continue;

        const int type_outer = types[sfirstneigh[n]];
        const CoordType* rad_coeff = coeffs
            + (type_central * ntypes + type_outer) * type_pair_stride;
        const CoordType* ang_coeff = rad_coeff + n_radial_basis * cheb;

        CoordType* warp_cheb = s_cheb + warp * RT_CHEB_SLOTS;
        // All lanes must have finished reading the previous neighbor's
        // scratch before lane 0 overwrites it.
        __syncwarp();
        if (lane == 0) {
            rt_nep_rq_chebyshev<CoordType>(warp_cheb,
                                           warp_cheb + RT_CHEB_MAX,
                                           cheb, rmax_radial, dist);
            rt_nep_rq_chebyshev<CoordType>(warp_cheb + 2*RT_CHEB_MAX,
                                           warp_cheb + 3*RT_CHEB_MAX,
                                           cheb, rmax_angular, dist);
        }
        __syncwarp();

        // S/D sums: lanes [0, n_rad) radial, [n_rad, n_rad+n_ang) angular
        // (n_rad + n_ang <= 32 for the supported limits).
        if (lane < n_radial_basis) {
            CoordType s = (CoordType)0.0;
            CoordType d = (CoordType)0.0;
            for (int xi=0; xi<cheb; xi++) {
                const CoordType cf = rad_coeff[lane*cheb + xi];
                s += cf * warp_cheb[xi];
                d += cf * warp_cheb[RT_CHEB_MAX + xi];
            }
            warp_cheb[RT_SRAD_OFF + lane] = s;
            warp_cheb[RT_DRAD_OFF + lane] = d;
        } else if (lane < n_radial_basis + n_angular_basis) {
            const int mu = lane - n_radial_basis;
            CoordType s = (CoordType)0.0;
            CoordType d = (CoordType)0.0;
            for (int xi=0; xi<cheb; xi++) {
                const CoordType cf = ang_coeff[mu*cheb + xi];
                s += cf * warp_cheb[2*RT_CHEB_MAX + xi];
                d += cf * warp_cheb[3*RT_CHEB_MAX + xi];
            }
            warp_cheb[RT_SANG_OFF + mu] = s;
            warp_cheb[RT_DANG_OFF + mu] = d;
        }
        __syncwarp();

        if (lane < n_radial_basis)
            atomicAdd(&s_dod[lane], warp_cheb[RT_SRAD_OFF + lane]);

        if ((nB > 0) && (dist <= rmax_angular)) {
            CoordType vec[3] = {v0, v1, v2};
            const CoordType inv_dist = (CoordType)1.0 / dist;
            for (int c=lane; c<num_S; c+=32) {
                const int mu = c / nB;
                const int rem = c - mu * nB;
                int l;
                int mp;
                rt_nep_decode_lm<CoordType>(rem, l, mp);
                CoordType B = (CoordType)0.0;
                rt_nep_blm_val<CoordType>(&B, l, mp, vec, dist);
                CoordType invl = (CoordType)1.0;
                for (int t=0; t<l; t++)
                    invl *= inv_dist;

                atomicAdd(&s_mom[c], warp_cheb[RT_SANG_OFF + mu] * B * invl);
            }
        }
    }

    // Cached neighbours: per-component sums over the cache (no Blm recompute,
    // no per-component atomics contention).
    if (ncache_n > 0) {
        for (int mu=tid; mu<n_radial_basis; mu+=bdim) {
            CoordType acc = (CoordType)0.0;
            for (int n=0; n<ncache_n; n++) {
                if (s_dist[n] <= rmax_radial)
                    acc += s_Srad[n*n_radial_basis + mu];
            }
            atomicAdd(&s_dod[mu], acc);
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
            for (int n=0; n<ncache_n; n++) {
                if ((s_dist[n] <= rmax_radial) && (s_dist[n] <= rmax_angular))
                    acc += s_Sang[n*n_angular_basis + mu]
                           * s_B[n*nB + rem]
                           * s_invpow[n*(l_max+1) + l];
            }
            atomicAdd(&s_mom[c], acc);
        }
    }
#endif
    __syncthreads();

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
        // Hidden activations: one warp per neuron, lanes over descriptors.
        for (int p=warp; p<num_neurons; p+=nwarps) {
            CoordType acc = (CoordType)0.0;
            for (int k=lane; k<num_desc; k+=32)
                acc += w0_tc[(size_t)p * num_desc + k] * (s_dod[k] / q_scaler[k]);
            for (int offset=16; offset>0; offset>>=1)
                acc += __shfl_down_sync(0xffffffff, acc, offset);
            if (lane == 0) {
                const CoordType hidden = acc + b0_tc[p];
                const CoordType h = rt_safe_tanh<CoordType>(hidden);
                s_h[p] = h;
                s_act[p] = w1_tc[p] * ((CoordType)1.0 - h * h);
            }
        }
        __syncthreads();

        CoordType partial = (CoordType)0.0;
        for (int p=tid; p<num_neurons; p+=bdim)
            partial += w1_tc[p] * s_h[p];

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
    for (int n=warp; n<snumneigh; n+=nwarps) {
        const CoordType v0 = srcs[n][0];
        const CoordType v1 = srcs[n][1];
        const CoordType v2 = srcs[n][2];
        const CoordType dist = sqrt(v0*v0 + v1*v1 + v2*v2);
        if (dist > rmax_radial)
            continue;

        const CoordType inv_dist = (CoordType)1.0 / dist;
        CoordType f0 = (CoordType)0.0;
        CoordType f1 = (CoordType)0.0;
        CoordType f2 = (CoordType)0.0;

        if (n < ncache_n) {
            // 6.9.1. Cached neighbour: S/D, Blm and d^{-l} come from the cache.
            if (lane < n_radial_basis) {
                const CoordType wgt = s_ddod[lane]
                                      * s_Drad[n*n_radial_basis + lane]
                                      * inv_dist;
                f0 += wgt * v0;
                f1 += wgt * v1;
                f2 += wgt * v2;
            }

            if ((nB > 0) && (dist <= rmax_angular) && (lane < nB)) {
                CoordType vec[3] = {v0, v1, v2};
                int l;
                int mp;
                rt_nep_decode_lm<CoordType>(lane, l, mp);

                const CoordType B = s_B[n*nB + lane];
                CoordType B_ders[3] = {(CoordType)0.0, (CoordType)0.0, (CoordType)0.0};
                rt_nep_blm_der2xyz<CoordType>(B_ders, l, mp, vec, dist);

                const CoordType C = s_invpow[n*(l_max+1) + l];
                const CoordType C_ders0 = -(CoordType)l * C * inv_dist * inv_dist * v0;
                const CoordType C_ders1 = -(CoordType)l * C * inv_dist * inv_dist * v1;
                const CoordType C_ders2 = -(CoordType)l * C * inv_dist * inv_dist * v2;

                for (int mu=0; mu<n_angular_basis; mu++) {
                    const CoordType wgt = s_dmom[mu*nB + lane];
                    const CoordType s_mu = s_Sang[n*n_angular_basis + mu];
                    const CoordType d_mu = s_Dang[n*n_angular_basis + mu] * inv_dist;
                    f0 += wgt * (v0 * d_mu * B * C + s_mu * (B_ders[0]*C + B*C_ders0));
                    f1 += wgt * (v1 * d_mu * B * C + s_mu * (B_ders[1]*C + B*C_ders1));
                    f2 += wgt * (v2 * d_mu * B * C + s_mu * (B_ders[2]*C + B*C_ders2));
                }
            }
        } else {
            // 6.9.2. Tail neighbour: on-the-fly warp path.
            const int type_outer = types[sfirstneigh[n]];
            const CoordType* rad_coeff = coeffs
                + (type_central * ntypes + type_outer) * type_pair_stride;
            const CoordType* ang_coeff = rad_coeff + n_radial_basis * cheb;

            CoordType* warp_cheb = s_cheb + warp * RT_CHEB_SLOTS;
            __syncwarp();
            if (lane == 0) {
                rt_nep_rq_chebyshev<CoordType>(warp_cheb,
                                               warp_cheb + RT_CHEB_MAX,
                                               cheb, rmax_radial, dist);
                rt_nep_rq_chebyshev<CoordType>(warp_cheb + 2*RT_CHEB_MAX,
                                               warp_cheb + 3*RT_CHEB_MAX,
                                               cheb, rmax_angular, dist);
            }
            __syncwarp();

            if (lane < n_radial_basis) {
                CoordType s = (CoordType)0.0;
                CoordType d = (CoordType)0.0;
                for (int xi=0; xi<cheb; xi++) {
                    const CoordType cf = rad_coeff[lane*cheb + xi];
                    s += cf * warp_cheb[xi];
                    d += cf * warp_cheb[RT_CHEB_MAX + xi];
                }
                warp_cheb[RT_SRAD_OFF + lane] = s;
                warp_cheb[RT_DRAD_OFF + lane] = d;
            } else if (lane < n_radial_basis + n_angular_basis) {
                const int mu = lane - n_radial_basis;
                CoordType s = (CoordType)0.0;
                CoordType d = (CoordType)0.0;
                for (int xi=0; xi<cheb; xi++) {
                    const CoordType cf = ang_coeff[mu*cheb + xi];
                    s += cf * warp_cheb[2*RT_CHEB_MAX + xi];
                    d += cf * warp_cheb[3*RT_CHEB_MAX + xi];
                }
                warp_cheb[RT_SANG_OFF + mu] = s;
                warp_cheb[RT_DANG_OFF + mu] = d;
            }
            __syncwarp();

            if (lane < n_radial_basis) {
                const CoordType wgt = s_ddod[lane]
                                      * warp_cheb[RT_DRAD_OFF + lane]
                                      * inv_dist;
                f0 += wgt * v0;
                f1 += wgt * v1;
                f2 += wgt * v2;
            }

            if ((nB > 0) && (dist <= rmax_angular) && (lane < nB)) {
                CoordType vec[3] = {v0, v1, v2};
                int l;
                int mp;
                rt_nep_decode_lm<CoordType>(lane, l, mp);

                CoordType B = (CoordType)0.0;
                CoordType B_ders[3] = {(CoordType)0.0, (CoordType)0.0, (CoordType)0.0};
                rt_nep_blm_val<CoordType>(&B, l, mp, vec, dist);
                rt_nep_blm_der2xyz<CoordType>(B_ders, l, mp, vec, dist);

                CoordType invl = (CoordType)1.0;
                for (int t=0; t<l; t++)
                    invl *= inv_dist;
                const CoordType C = invl;
                const CoordType C_ders0 = -(CoordType)l * invl * inv_dist * inv_dist * v0;
                const CoordType C_ders1 = -(CoordType)l * invl * inv_dist * inv_dist * v1;
                const CoordType C_ders2 = -(CoordType)l * invl * inv_dist * inv_dist * v2;

                for (int mu=0; mu<n_angular_basis; mu++) {
                    const CoordType wgt = s_dmom[mu*nB + lane];
                    const CoordType s_mu = warp_cheb[RT_SANG_OFF + mu];
                    const CoordType d_mu = warp_cheb[RT_DANG_OFF + mu] * inv_dist;
                    f0 += wgt * (v0 * d_mu * B * C + s_mu * (B_ders[0]*C + B*C_ders0));
                    f1 += wgt * (v1 * d_mu * B * C + s_mu * (B_ders[1]*C + B*C_ders1));
                    f2 += wgt * (v2 * d_mu * B * C + s_mu * (B_ders[2]*C + B*C_ders2));
                }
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
