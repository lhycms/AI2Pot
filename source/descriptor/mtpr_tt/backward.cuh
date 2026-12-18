// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#include "../mtpr_rt/include/linearMtpRt_kernels.cuh"

#ifndef MAX_ALPHA_MOMENTS_COUNT
#error "Unsupported MAX_MTP_LEVEL: no MTP capacity is defined"
#endif

namespace ai2pot::mtpr_tt {

// One block owns a site. Differentiate the energy and its directional
// derivative together. For edge ij the direction is dL/dFi - dL/dFj
// minus (dL/dV) rij. Thus only one tangent per moment is needed.
template<class T>
struct Model {
    const T *coeff, *weights, *q;
    const int *mapping;
    const int (*basic)[4], (*products)[4];
    int moments, bases, edges, descriptors, channels, cheb, types;
    T rmax, rmin, scale;
};

template<class T>
struct Batch {
    const int *counts, *ilist, *degree, *neighbors, *types;
    const T (*r)[3];
    int atoms, width;
};

// Apply the product rule to (value, tangent), then its transpose to
// (adjoint, directional derivative of adjoint). The energy residual
// enters the latter at the scalar moment seeds.
template<bool Reverse, bool Cached, class T>
__device__ void products(const Model<T>& model, const int* schedule,
                         T* m, T* t, T* g, T* h)
{
    const int* degrees = schedule + mtp_schedule::RT_SCHEDULE_EXTRA;
    const int* offsets = degrees + model.moments;
    const int packed = (int(offsets - schedule) + model.moments + 4) & ~3;
    const auto* entries = reinterpret_cast<const int2*>(schedule + packed);
    const bool compact = schedule[1] & mtp_schedule::COMPACT;
    const int depth = schedule[0];
    for (int step = 2; step <= depth; ++step) {
        const int level = Reverse ? depth + 2 - step : step;
        const int start = compact ? offsets[level - 1] : 0;
        const int stop = compact ? offsets[level] : model.edges;
        for (int j = start + threadIdx.x; j < stop; j += blockDim.x) {
            int a, b, d;
            T c;
            if (compact) {
                const int2 v = entries[j];
                a = v.x & 1023;
                b = (v.x >> 10) & 1023;
                d = v.x >> 20;
                c = T(v.y);
            } else {
                const int* row = model.products[j];
                d = row[3];
                if (degrees[d] != level) continue;
                a = row[0];
                b = row[1];
                c = T(row[2]);
            }
            if constexpr (Reverse) {
                const T gc = g[d] * c, hc = h[d] * c;
                if constexpr (!Cached) {
                    atomicAdd(g + a, gc * m[b]);
                    atomicAdd(g + b, gc * m[a]);
                }
                atomicAdd(h + a, hc * m[b] + gc * t[b]);
                atomicAdd(h + b, hc * m[a] + gc * t[a]);
            } else {
                if constexpr (!Cached) atomicAdd(m + d, c * m[a] * m[b]);
                atomicAdd(t + d, c * (t[a] * m[b] + m[a] * t[b]));
            }
        }
        __syncthreads();
    }
}

// Keep typical FP32 environments in one tile. Limit the FP64 shared
// memory footprint and pad each row to avoid power-of-two bank strides.
template<class T>
constexpr int neighbor_tile = sizeof(T) == 4 ? 56 : 32;
constexpr int K = MAX_ALPHA_INDEX_BASIC;

template<class T>
__device__ void angular(const T* powers, const int* row, T& value, T& tangent)
{
    constexpr int Stride = neighbor_tile<T> + 1;
    const T* x = powers + row[1] * Stride;
    const T* y = powers + (K + row[2]) * Stride;
    const T* z = powers + (2*K + row[3]) * Stride;
    constexpr int D = 3*K*Stride;
    value = x[0] * y[0] * z[0];
    tangent = (x[D] * y[0] + x[0] * y[D]) * z[0] + x[0] * y[0] * z[D];
}

// Cache powers of the unit vector and their tangents. Recurrences
// avoid division by an individual Cartesian component (which can be 0).
template<class T>
__device__ void geometry(const T* r, const T* fi, const T* fj, const T* v,
                         T* powers, T& dist, T& dr)
{
    constexpr int Stride = neighbor_tile<T> + 1;
    dist = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
    const T inv = T(1) / dist;
    T u[3], du[3];
    dr = 0;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        u[a] = r[a] * inv;
        du[a] = fi[a] - fj[a];
        if (v)
            for (int b = 0; b < 3; ++b) du[a] -= v[3*a+b] * r[b];
        dr += u[a] * du[a];
    }
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        const T delta = (du[a] - u[a] * dr) * inv;
        T p = 1, dp = 0;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            powers[(a*K+k)*Stride] = p;
            powers[((3+a)*K+k)*Stride] = dp;
            dp = dp * u[a] + p * delta;
            p *= u[a];
        }
    }
}

template<class T>
__host__ __device__ size_t shared_bytes(int moments, int channels, int cheb)
{
    constexpr int Stride = neighbor_tile<T> + 1;
    return sizeof(T) * (4*moments + Stride*(6*K + 2*cheb + 2*channels));
}

template<class T, int Cheb, class Seed, bool Cached>
__device__ __forceinline__ void loss_backward_impl(
                              Model<T> model, Batch<T> batch, const int* schedule,
                              const T* de, const T* df, const T* dv,
                              T* dc, Seed seed, T* db)
{
    constexpr int Tile = neighbor_tile<T>;
    constexpr int Stride = neighbor_tile<T> + 1;
    const int frame = blockIdx.y, tid = threadIdx.x;
    if (blockIdx.x >= batch.counts[frame]) return;
    const int base = frame * batch.atoms;
    const int i = base + batch.ilist[base + blockIdx.x];
    const int center = batch.types[i], count = batch.degree[i];
    const int channels = model.channels, cheb = Cheb ? Cheb : model.cheb;
    const int M = model.moments;
    extern __shared__ double storage[];
    T* m = reinterpret_cast<T*>(storage);
    T* t = m + M;
    T* g = t + M;
    T* h = g + M;
    T* powers = h + M;
    T* basis = powers + 6*K*Stride;
    T* dbasis = basis + cheb*Stride;
    T* radial = dbasis + cheb*Stride;
    T* dradial = radial + channels*Stride;
    __shared__ int pair[Tile];
    __shared__ unsigned masks[Cached ? 8 : 1];
    __shared__ uchar4 rows[Cached ? 256 : 1];
    if constexpr (Cached) {
        if (tid < model.bases) {
            const int* r = model.basic[tid];
            rows[tid] = make_uchar4(r[0], r[1], r[2], r[3]);
        }
        const T* site = seed.site(i, M);
        for (int q = tid; q < M; q += blockDim.x) {
            m[q] = site[q];
            g[q] = site[M+q];
            t[q] = h[q] = 0;
        }
    } else {
        for (int q = tid; q < 4*M; q += blockDim.x) m[q] = 0;
    }
    __syncthreads();

    // Ascend through the tiles to assemble m and t. Descend to project
    // g and h onto the radial parameters, reusing the last tile.
    int start = 0;
    auto fill = [&](int n) {
        if (tid < n) {
            const int edge = i * batch.width + start + tid;
            const int j = base + batch.neighbors[edge];
            pair[tid] = center * model.types + batch.types[j];
            T r, dr;
            geometry(batch.r[edge], df + 3*i, df + 3*j, dv ? dv + 9*frame : nullptr,
                     powers + tid, r, dr);
            constexpr int Max = Cheb ? Cheb : mtpr_rt::RT_MAX_CHEBYSHEV_SIZE;
            T b[Max], d[Max];
            // Outside the cutoff high-order polynomials can overflow
            // before multiplication by the zero switch.
            if (r <= model.rmax)
                mtpr_rt::rt_find_rq_chebyshev(b, d, cheb, model.rmax, model.rmin, r);
            for (int k = 0; k < cheb; ++k) {
                basis[k*Stride+tid] = r <= model.rmax ? model.scale * b[k] : T(0);
                dbasis[k*Stride+tid] = r <= model.rmax ? model.scale * d[k] * dr : T(0);
            }
        }
        __syncthreads();
    };

    while (start < count) {
        const int n = min(Tile, count - start);
        fill(n);
        for (int p = tid; p < n*channels; p += blockDim.x) {
            const int l = p % n, mu = p / n;
            const T* c = model.coeff + (pair[l]*channels + mu)*cheb;
            T s = 0, ds = 0;
            for (int k = 0; k < cheb; ++k) {
                s += c[k] * basis[k*Stride+l];
                ds += c[k] * dbasis[k*Stride+l];
            }
            radial[mu*Stride+l] = s;
            dradial[mu*Stride+l] = ds;
        }
        __syncthreads();
        for (int q = tid; q < model.bases; q += blockDim.x) {
            const int* row = model.basic[q];
            T value = m[q], tangent = t[q];
            #pragma unroll 8
            for (int l = 0; l < n; ++l) {
                T p, dp;
                angular(powers + l, row, p, dp);
                const int idx = row[0]*Stride+l;
                if constexpr (!Cached) value += p * radial[idx];
                tangent += p * dradial[idx] + dp * radial[idx];
            }
            if constexpr (!Cached) m[q] = value;
            t[q] = tangent;
        }
        __syncthreads();
        if (start + n == count) break;
        start += Tile;
    }

    products<false, Cached>(model, schedule, m, t, g, h);
    if constexpr (Cached)
        seed(model, frame, center, de[frame], m, t, h, dradial + channels*Stride, i);
    else
        seed(model, frame, center, de[frame], m, t, g, h, dradial + channels*Stride);
    if (tid == 0) atomicAdd(db + frame*model.types+center, de[frame]);
    __syncthreads();
    products<true, Cached>(model, schedule, m, t, g, h);

    for (; start >= 0 && count; start -= Tile) {
        const int n = min(Tile, count - start);
        if (start + n < count) fill(n);
        // Partition by basic moment rather than by channel. Each group
        // covers all neighbours and reduces a slice of the Cartesian
        // components. Reuse the radial tile for the partial derivatives.
        for (int p = tid; p < 2*channels*Stride; p += blockDim.x) radial[p] = 0;
        // For small type maps collect neighbour bitsets. The projection
        // below then issues only one global update per site/parameter.
        if constexpr (Cached) {
            if (model.types <= 4) {
                const int warp = tid / 32;
                const int l = tid%32 + (warp%2)*32;
                const unsigned mask = __ballot_sync(0xffffffff,
                    l < n && pair[l] == center * model.types + warp/2);
                if (tid%32 == 0) masks[warp] = mask;
            }
        }
        __syncthreads();
        constexpr int group = (Tile + 31) / 32 * 32;
        const int lane = tid % group;
        if (lane < n) {
            const int groups = blockDim.x / group;
            const int part = tid / group;
            const int begin = model.bases * part / groups;
            const int end = model.bases * (part + 1) / groups;
            int mu = -1;
            T a = 0, b = 0;
            auto flush = [&] {
                atomicAdd(radial + mu*Stride+lane, a);
                atomicAdd(dradial + mu*Stride+lane, b);
            };
            #pragma unroll 4
            for (int q = begin; q < end; ++q) {
                int local[4];
                const int* row = model.basic[q];
                if constexpr (Cached) {
                    if (model.bases <= 256) {
                        const uchar4 v = rows[q];
                        local[0] = v.x;
                        local[1] = v.y;
                        local[2] = v.z;
                        local[3] = v.w;
                        row = local;
                    }
                }
                if (mu != row[0]) {
                    if (mu >= 0) flush();
                    mu = row[0];
                    a = b = 0;
                }
                T v, dvq;
                angular(powers + lane, row, v, dvq);
                a += h[q]*v + g[q]*dvq;
                b += g[q]*v;
            }
            if (mu >= 0) flush();
        }
        __syncthreads();
        if (Cached && model.types <= 4) {
            for (int p = tid; p < model.types*channels*cheb; p += blockDim.x) {
                const int outer = p / (channels*cheb), mu = (p/cheb)%channels, k = p%cheb;
                T grad = 0;
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    unsigned bits = masks[2*outer+w];
                    while (bits) {
                        const int l = 32*w + __ffs(bits)-1;
                        grad += radial[mu*Stride+l]*basis[k*Stride+l]
                              + dradial[mu*Stride+l]*dbasis[k*Stride+l];
                        bits &= bits-1;
                    }
                }
                const int base_idx = (frame*model.types+center)*model.types*channels*cheb;
                atomicAdd(dc + base_idx + p, grad);
            }
        } else {
            for (int p = tid; p < n*channels; p += blockDim.x) {
                const int l = p % n, mu = p / n;
                const T a = radial[mu*Stride+l], b = dradial[mu*Stride+l];
                const int idx = ((frame*model.types*model.types + pair[l])*channels + mu)*cheb;
                for (int k = 0; k < cheb; ++k)
                    atomicAdd(dc + idx + k, a*basis[k*Stride+l] + b*dbasis[k*Stride+l]);
            }
        }
        if (Cached && !start) break;
        __syncthreads();
    }
}

template<class T, int Cheb, class Seed>
__global__ void loss_backward(Model<T> model, Batch<T> batch, const int* schedule,
                              const T* de, const T* df, const T* dv,
                              T* dc, Seed seed, T* db)
{
    loss_backward_impl<T, Cheb, Seed, false>(model, batch, schedule, de, df, dv, dc, seed, db);
}

} // namespace ai2pot::mtpr_tt
