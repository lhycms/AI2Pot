// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#include <cuda_runtime.h>
#include <utility>

namespace ai2pot::mtp_polynomial {

// Number of Cartesian monomials with total degree strictly below k.
__host__ __device__ constexpr int offset(int k)
{
    return k * (k + 1) * (k + 2) / 6;
}

// Each radial channel contains degrees 0..max(0, max_degree - 2*mu).
// Odd max_degree has one final scalar-only channel.
__host__ __device__ constexpr int channel_start(int max_degree, int mu)
{
    int start = 0;
    for (int i=0; i<mu; ++i)
        start += offset(max_degree - 2*i + 1);
    return start;
}

// Check the actual model order once in the schedule block. A matching
// component count alone does not guarantee canonical tensor ordering.
template<int MaxDegree>
__device__ inline bool canonical(int count, const int (*basic)[4])
{
    constexpr int channels = (MaxDegree + 1) / 2 + 1;
    constexpr int expected = channel_start(MaxDegree, channels-1) + 1;
    if (count != expected)
        return false;
    bool valid = true;
    for (int i=threadIdx.x; i<count; i+=blockDim.x) {
        const int mu = basic[i][0], x = basic[i][1], y = basic[i][2], z = basic[i][3];
        const int k = x + y + z;
        if (mu < 0 || mu >= channels || min(x,min(y,z)) < 0 ||
            k > max(0, MaxDegree - 2*mu) ||
            i != channel_start(MaxDegree, mu) + offset(k) + (y+z)*(y+z+1)/2 + z)
            valid = false;
    }
    return __syncthreads_and(valid);
}

// One warp per degree, one lane per neighbour. Evaluate the homogeneous
// polynomial and its three Cartesian derivatives together. Horner's rule
// in x and y avoids storing or looking up a derivative per component.
template<int K, int MaxDegree>
__device__ __forceinline__ float3 rank_force(
    float x, float y, float z, float inv, float inv_k,
    const float* S, const float* D, const float* dmom)
{
    float fx = 0, fy = 0, fz = 0, radial = 0;
    constexpr int channels = 1 + (MaxDegree-K)/2 + (K==0 && MaxDegree%2);
    #pragma unroll
    for (int mu=0; mu<channels; ++mu) {
        const float* a = dmom + channel_start(MaxDegree, mu) + offset(K);
        float p = 0, dx = 0, dy = 0, dz = 0;
        #pragma unroll
        for (int row=0; row<=K; ++row) {
            float q = 0, qy = 0, qz = 0, zp = 1, dzp = 0;
            #pragma unroll
            for (int j=0; j<=row; ++j) {
                const float c = a[row*(row+1)/2+j];
                qy = qy*y + q;
                qz = qz*y + c*dzp;
                q = q*y + c*zp;
                dzp = (j+1)*zp;
                zp *= z;
            }
            dx = dx*x + p;
            dy = dy*x + qy;
            dz = dz*x + qz;
            p = p*x + q;
        }
        fx += S[mu]*dx;
        fy += S[mu]*dy;
        fz += S[mu]*dz;
        radial += p * (D[mu] - K*inv*S[mu]);
    }
    radial *= inv;
    return make_float3(inv_k*(fx+x*radial), inv_k*(fy+y*radial), inv_k*(fz+z*radial));
}

template<class F, int... K>
__device__ __forceinline__ void for_degrees(F store, std::integer_sequence<int, K...>)
{
    (store(std::integral_constant<int, K>{}), ...);
}

// All lanes participate, including zero contributions from the last tile.
__device__ __forceinline__ void add_warp_sum(float* dst, float value)
{
    #pragma unroll
    for (int off=16; off; off/=2)
        value += __shfl_down_sync(0xffffffff, value, off);
    if (threadIdx.x%32 == 0)
        atomicAdd(dst, value);
}

template<int MaxDegree, int Powers, int Warps, bool Virial, bool WarpReduce = false>
__device__ __forceinline__ void cached_forces(
    int count, int channels, float cutoff, const float* dist, const float* vec,
    const float* invdp, const float* S, const float* D, const float* dmom,
    float* scratch, const int* neighbours, float (*force)[3], float* center, float* virial)
{
    static_assert(MaxDegree < Powers);
    const int warp = threadIdx.x / 32;
    // Forward evaluation has finished. Reuse the Cartesian power cache
    // as degree-major force planes, with contiguous lanes per plane.
    for (int n=threadIdx.x%32; n<count; n+=32) {
        if (dist[n] > cutoff)
            continue;
        const float x = vec[3*n], y = vec[3*n+1], z = vec[3*n+2];
        auto store = [&](auto degree) {
            constexpr int k = decltype(degree)::value;
            if (warp == k % Warps) {
                const float3 f = rank_force<k, MaxDegree>(
                    x,y,z,invdp[n*Powers+1],invdp[n*Powers+k],
                    S+n*channels,D+n*channels,dmom);
                scratch[(3*k+0)*count+n] = f.x;
                scratch[(3*k+1)*count+n] = f.y;
                scratch[(3*k+2)*count+n] = f.z;
            }
        };
        for_degrees(store, std::make_integer_sequence<int, MaxDegree+1>{});
    }
    __syncthreads();
    const int limit = WarpReduce ? (count+31)/32*32 : count;
    for (int n=threadIdx.x; n<limit; n+=blockDim.x) {
        const bool valid = n<count && !(dist[n] > cutoff);
        if (!WarpReduce && !valid)
            continue;
        #pragma unroll
        for (int d=0; d<3; ++d) {
            float f = 0;
            if (valid) {
                #pragma unroll
                for (int k=0; k<=MaxDegree; ++k)
                    f += scratch[(3*k+d)*count+n];
                atomicAdd(&force[neighbours[n]][d], -f);
            }
            if constexpr (WarpReduce) add_warp_sum(center+d, f);
            else atomicAdd(center+d, f);
            if constexpr (Virial) {
                #pragma unroll
                for (int a=0; a<3; ++a) {
                    const float v = valid ? -f*vec[3*n+a] : 0.f;
                    if constexpr (WarpReduce) add_warp_sum(virial+3*d+a, v);
                    else atomicAdd(virial+3*d+a, v);
                }
            }
        }
    }
}

} // namespace ai2pot::mtp_polynomial
