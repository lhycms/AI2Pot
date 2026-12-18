// SPDX-License-Identifier: LGPL-3.0-only
#pragma once
#include "../nep_rt/include/nepRt_kernels.cuh"
#include "../training_tt/neural_seed.cuh"

namespace ai2pot::nep_tt {

template<class T>
struct Model {
    const T *coeff, *weights, *q;
    int types, radial, angular, lmax, descriptors, cheb;
    T rc, ac;
};

template<class T>
struct Batch {
    const int *counts, *ilist, *degree, *neighbors, *types;
    const T (*r)[3];
    int atoms, width;
};

struct Head {
    template<class T>
    static __device__ int index(const Model<T>&, int k) { return k; }

    template<class T>
    static __device__ T activate(T x) { return nep_rt::rt_safe_tanh(x); }
};

// Cache each cutoff's switched basis and tangent once per neighbour.
// Using the same pair for the transpose also avoids repeating the recurrence
// for every channel of the coefficient gradient.
template<class T>
__device__ void basis(T* values, T* tangents, int size, T rc, T r, T dr, bool active)
{
    if (!active) {
        for (int k = 0; k < size; ++k) values[k] = tangents[k] = 0;
        return;
    }
    T sw, dsw;
    nep_rt::rt_nep_switch(sw, dsw, rc, r);
    const T x = r / rc - 1, u = 2*x*x - 1, du = 4*x / rc;
    T prev = 1, dprev = 0, v = u, dv = 1;
    values[0] = sw;
    tangents[0] = dsw * dr;
    for (int k = 1; k < size; ++k) {
        const T f = (1 + v) * T(0.5);
        values[k] = sw * f;
        tangents[k] = (dsw*f + sw * (du*T(0.5)*dv)) * dr;
        const T next = 2*u*v - prev, dnext = 2*v + 2*u*dv - dprev;
        prev = v;
        dprev = dv;
        v = next;
        dv = dnext;
    }
}

template<class T>
constexpr int Tile = sizeof(T) == sizeof(double) ? 16 : 32;

template<class T, int TileSize = Tile<T>>
size_t shared_bytes(int descriptors, int angular, int lmax, int channels, int neurons, int cheb)
{
    const int nb = lmax * (lmax + 2);
    return sizeof(T) * (4*descriptors + 2*angular*nb + 2*neurons
                        + TileSize * (3 + 2*(nb+1) + 4*cheb + (TileSize == 96 ? 2 : 0) + 2*channels));
}

// One site per block. Propagate the loss direction through the descriptor
// and neural network, then apply the transposed derivative to the basis.
template<class T, int Cheb, bool Wide = false>
__global__ void loss_backward(Model<T> model, Batch<T> batch,
                              const T* de, const T* df, const T* dv,
                              T* dc, training_tt::NeuralSeed<T, Head> seed, T* db)
{
    const int tid = threadIdx.x, frame = blockIdx.y;
    if (blockIdx.x >= batch.counts[frame]) return;
    const int base = frame * batch.atoms;
    const int i = base + batch.ilist[base + blockIdx.x];
    const int center = batch.types[i], count = batch.degree[i];
    // The wide variant keeps a full row of up to 96 neighbours live
    // through the transpose. Dispatch only for the fixed 4+4, L=4 shape.
    if constexpr (Wide) {
        model.radial = model.angular = model.lmax = 4;
        model.descriptors = 20;
    }
    const int nr = model.radial, channels = nr + model.angular;
    const int L = model.lmax, nb = L*(L+2), ns = model.angular*nb;
    const int nd = model.descriptors, cheb = Cheb ? Cheb : model.cheb;
    constexpr int tile = Wide ? 96 : Tile<T>;
    extern __shared__ double storage[];
    T* x = reinterpret_cast<T*>(storage);
    T* dx = x + nd;
    T* g = dx + nd;
    T* h = g + nd;
    T* s = h + nd;
    T* ds = s + ns;
    T* scratch = ds + ns;
    T* du = scratch + 2*seed.neurons;
    T* b = du + 3*tile;
    T* dbasis = b + tile*(nb+1);
    T* phi = dbasis + tile*(nb+1);
    // Odd pitch avoids 16-way shared-memory bank conflicts during basis fill.
    const int pitch = 2*cheb + int(Wide);
    T* dphi = phi + tile*pitch;
    T* radial = dphi + tile*pitch;
    T* tangent = radial + tile*channels;
    __shared__ int pair[tile];
    __shared__ unsigned active[Wide ? 3 : 1];
    // One lane per (outer type, channel, Chebyshev term) for four species.
    __shared__ unsigned by_type[Wide ? 12 : 1];

    for (int k = tid; k < 4*nd + 2*ns; k += blockDim.x) x[k] = 0;
    __syncthreads();

    // B_lm(r)/|r|^l = B_lm(u). Differentiating on the unit sphere folds
    // the inverse-power derivative into du, including on Cartesian axes.
    auto fill = [&](int start, int n) {
        bool angular = false;
        if (tid < n) {
            const int edge = i*batch.width + start + tid;
            const int j = base + batch.neighbors[edge];
            pair[tid] = center * model.types + batch.types[j];
            const T* r = batch.r[edge];
            const T dist = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
            const T inv = T(1)/dist;
            T u[3], direction[3], dr = 0;
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                u[a] = r[a] * inv;
                direction[a] = df[3*i+a] - df[3*j+a];
                if (dv)
                    for (int k = 0; k < 3; ++k) direction[a] -= dv[9*frame+3*a+k] * r[k];
                dr += u[a] * direction[a];
            }
            angular = nb && dist <= model.rc && dist <= model.ac;
            for (int a = 0; a < 3; ++a)
                du[3*tid+a] = angular ? (direction[a] - u[a]*dr)*inv : T(0);
            T* row = b + tid*(nb+1);
            if (angular) {
                #pragma unroll
                for (int l = 1; l <= nep_rt::RT_L_MAX; ++l) {
                    if (l <= L) {
                        #pragma unroll
                        for (int p = 0; p <= 2*l; ++p)
                            nep_rt::rt_nep_blm_val(row + l*l-1+p, l, p, u, T(1));
                    }
                }
            } else {
                for (int k = 0; k < nb; ++k) row[k] = 0;
            }
            const int off = tid*pitch;
            basis(phi+off, dphi+off, cheb, model.rc, dist, dr, dist <= model.rc);
            basis(phi+off+cheb, dphi+off+cheb, cheb, model.ac, dist, dr, angular);
        }
        if constexpr (Wide) {
            if (tid < tile) {
                unsigned mask = __ballot_sync(0xffffffff, angular);
                if (tid % 32 == 0) active[tid/32] = mask;
                if (model.types == 4) {
                    for (int t = 0; t < 4; ++t) {
                        unsigned group = __ballot_sync(0xffffffff, tid < n && pair[tid] == center*4+t);
                        if (tid % 32 == 0) by_type[3*t+tid/32] = group;
                    }
                }
            }
        }
        __syncthreads();
        for (int k = tid; k < n*nb; k += blockDim.x) {
            const int j = k / nb, rem = k % nb;
            if (Wide && !(active[j/32] & (1u << (j%32)))) continue;
            int l, mp;
            nep_rt::rt_nep_decode_lm<T>(rem, l, mp);
            const auto grad = nep_rt::gradients[rem];
            const T* row = b + j*(nb+1);
            using nep_rt::rt_gradient_term;
            const T gx = rt_gradient_term(row, grad.x, l) + rt_gradient_term(row, grad.x2, l);
            const T gy = rt_gradient_term(row, grad.y, l) + rt_gradient_term(row, grad.y2, l);
            const T gz = rt_gradient_term(row, grad.z, l);
            dbasis[j*(nb+1)+rem] = gx*du[3*j] + gy*du[3*j+1] + gz*du[3*j+2];
        }
        __syncthreads();
    };

    int start = 0;
    while (start < count) {
        const int n = min(tile, count-start);
        fill(start, n);
        for (int k = tid; k < n*channels; k += blockDim.x) {
            const int j = k / channels, mu = k % channels;
            const T* c = model.coeff + (pair[j]*channels + mu)*cheb;
            const int off = j*pitch + (mu >= nr)*cheb;
            T v = 0, d = 0;
            for (int p = 0; p < cheb; ++p) {
                v += c[p] * phi[off+p];
                d += c[p] * dphi[off+p];
            }
            radial[k] = v;
            tangent[k] = d;
        }
        __syncthreads();
        // Four warps sum radial channels while the others form moments.
        // A serial reduction over all 96 edges would stall the entire block.
        if (Wide && tid < 128) {
            const int mu = tid/32;
            T v = 0, d = 0;
            for (int j = tid%32; j < n; j += 32) {
                v += radial[j*channels + mu];
                d += tangent[j*channels + mu];
            }
            for (int stride = 16; stride; stride /= 2) {
                v += __shfl_down_sync(0xffffffff, v, stride);
                d += __shfl_down_sync(0xffffffff, d, stride);
            }
            if (tid%32 == 0) {
                x[mu] += v;
                dx[mu] += d;
            }
        }
        for (int k = Wide ? (tid < 128 ? nr+ns : tid-128+nr) : tid; k < nr+ns; k += blockDim.x) {
            const bool angular = k >= nr;
            const int mu = angular ? nr + (k-nr)/nb : k;
            const int rem = angular ? (k-nr)%nb : 0;
            T v = 0, d = 0;
            // Visit angular edges in their original order, skipping zero
            // contributions beyond the angular cutoff.
            if (Wide && angular) {
                for (int warp = 0; warp < 3; ++warp) {
                    for (unsigned mask = active[warp]; mask; mask &= mask-1) {
                        const int j = 32*warp + __ffs(mask)-1;
                        const int idx = j*channels + mu, q = j*(nb+1) + rem;
                        v += radial[idx]*b[q];
                        d += tangent[idx]*b[q] + radial[idx]*dbasis[q];
                    }
                }
            } else for (int j = 0; j < n; ++j) {
                const int idx = j*channels + mu;
                if (angular) {
                    const int q = j*(nb+1) + rem;
                    v += radial[idx]*b[q];
                    d += tangent[idx]*b[q] + radial[idx]*dbasis[q];
                } else {
                    v += radial[idx];
                    d += tangent[idx];
                }
            }
            if (angular) {
                s[k-nr] += v;
                ds[k-nr] += d;
            } else {
                x[k] += v;
                dx[k] += d;
            }
        }
        __syncthreads();
        if (start+n == count) break;
        start += tile;
    }

    // Angular descriptors are weighted sums of squares of the moments.
    for (int k = tid; k < nd-nr; k += blockDim.x) {
        const int mu = k/L, l = k%L + 1;
        T v = 0, d = 0;
        for (int mp = 0; mp <= 2*l; ++mp) {
            const int rem = l*l-1+mp, j = mu*nb + rem;
            const T weight = T(mp ? 2 : 1) * T(nep_rt::RT_C3B[rem]);
            v += weight * s[j] * s[j];
            d += 2*weight * s[j] * ds[j];
        }
        x[nr+k] = v;
        dx[nr+k] = d;
    }
    __syncthreads();
    seed(model, frame, center, de[frame], x, dx, g, h, scratch);
    if (tid == 0) atomicAdd(db + frame*model.types + center, de[frame]);
    __syncthreads();

    // Reuse the moment buffers for their two adjoints.
    for (int k = tid; k < ns; k += blockDim.x) {
        const int rem = k % nb;
        int l, mp;
        nep_rt::rt_nep_decode_lm<T>(rem, l, mp);
        const int q = nr + (k/nb)*L + l-1;
        const T weight = T(mp ? 4 : 2) * T(nep_rt::RT_C3B[rem]);
        ds[k] = weight * (s[k]*h[q] + ds[k]*g[q]);
        s[k] = weight * s[k]*g[q];
    }
    __syncthreads();
    for (; start >= 0 && count; start -= tile) {
        const int n = min(tile, count-start);
        if (start+n < count) fill(start, n);
        for (int k = tid; k < n*channels; k += blockDim.x) {
            const int j = k/channels, mu = k%channels;
            T a = 0, z = 0;
            if (mu < nr) {
                a = h[mu];
                z = g[mu];
            } else {
                if (Wide && !(active[j/32] & (1u << (j%32)))) continue;
                for (int rem = 0; rem < nb; ++rem) {
                    const int q = j*(nb+1)+rem, c = (mu-nr)*nb+rem;
                    a += ds[c]*b[q] + s[c]*dbasis[q];
                    z += s[c]*b[q];
                }
            }
            if (Wide && model.types == 4) {
                radial[k] = a;
                tangent[k] = z;
                continue;
            }
            const int off = j*pitch + (mu >= nr)*cheb;
            const int dst = ((frame*model.types*model.types + pair[j])*channels + mu)*cheb;
            for (int p = 0; p < cheb; ++p)
                atomicAdd(dc + dst+p, a*phi[off+p] + z*dphi[off+p]);
        }
        __syncthreads();
        if (Wide && model.types == 4) {
            // Reduce in neighbour order and issue one coalesced atomic per
            // coefficient instead of eight strided atomics per edge/channel.
            const int outer = tid/64, mu = (tid/8)%8, p = tid%8;
            T sum = 0;
            for (int warp = 0; warp < 3; ++warp) {
                unsigned mask = by_type[3*outer + warp];
                if (mu >= nr) mask &= active[warp];
                for (; mask; mask &= mask-1) {
                    const int j = 32*warp + __ffs(mask)-1;
                    const int k = j*channels + mu;
                    const int off = j*pitch + (mu >= nr)*cheb + p;
                    sum += radial[k]*phi[off] + tangent[k]*dphi[off];
                }
            }
            atomicAdd(dc + (frame*4 + center)*256 + tid, sum);
            __syncthreads();
        }
    }
}

} // namespace ai2pot::nep_tt
