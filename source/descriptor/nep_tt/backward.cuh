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

template<class T>
size_t shared_bytes(int descriptors, int angular, int lmax, int channels, int neurons, int cheb)
{
    const int nb = lmax * (lmax + 2);
    return sizeof(T) * (4*descriptors + 2*angular*nb + 2*neurons
                        + Tile<T> * (3 + 2*(nb+1) + 4*cheb + 2*channels));
}

// One site per block. Propagate the loss direction through the descriptor
// and neural network, then apply the transposed derivative to the basis.
template<class T, int Cheb>
__global__ void loss_backward(Model<T> model, Batch<T> batch,
                              const T* de, const T* df, const T* dv,
                              T* dc, training_tt::NeuralSeed<T, Head> seed, T* db)
{
    const int tid = threadIdx.x, frame = blockIdx.y;
    if (blockIdx.x >= batch.counts[frame]) return;
    const int base = frame * batch.atoms;
    const int i = base + batch.ilist[base + blockIdx.x];
    const int center = batch.types[i], count = batch.degree[i];
    const int nr = model.radial, channels = nr + model.angular;
    const int L = model.lmax, nb = L*(L+2), ns = model.angular*nb;
    const int nd = model.descriptors, cheb = Cheb ? Cheb : model.cheb;
    constexpr int tile = Tile<T>;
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
    T* dphi = phi + 2*tile*cheb;
    T* radial = dphi + 2*tile*cheb;
    T* tangent = radial + tile*channels;
    __shared__ int pair[tile];

    for (int k = tid; k < 4*nd + 2*ns; k += blockDim.x) x[k] = 0;
    __syncthreads();

    // B_lm(r)/|r|^l = B_lm(u). Differentiating on the unit sphere folds
    // the inverse-power derivative into du, including on Cartesian axes.
    auto fill = [&](int start, int n) {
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
            const bool angular = nb && dist <= model.rc && dist <= model.ac;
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
            const int off = 2*tid*cheb;
            basis(phi+off, dphi+off, cheb, model.rc, dist, dr, dist <= model.rc);
            basis(phi+off+cheb, dphi+off+cheb, cheb, model.ac, dist, dr, angular);
        }
        __syncthreads();
        for (int k = tid; k < n*nb; k += blockDim.x) {
            const int j = k / nb, rem = k % nb;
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
            const int off = (2*j + (mu >= nr))*cheb;
            T v = 0, d = 0;
            for (int p = 0; p < cheb; ++p) {
                v += c[p] * phi[off+p];
                d += c[p] * dphi[off+p];
            }
            radial[k] = v;
            tangent[k] = d;
        }
        __syncthreads();
        for (int k = tid; k < nr+ns; k += blockDim.x) {
            const bool angular = k >= nr;
            const int mu = angular ? nr + (k-nr)/nb : k;
            const int rem = angular ? (k-nr)%nb : 0;
            T v = 0, d = 0;
            for (int j = 0; j < n; ++j) {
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
                for (int rem = 0; rem < nb; ++rem) {
                    const int q = j*(nb+1)+rem, c = (mu-nr)*nb+rem;
                    a += ds[c]*b[q] + s[c]*dbasis[q];
                    z += s[c]*b[q];
                }
            }
            const int off = (2*j + (mu >= nr))*cheb;
            const int dst = ((frame*model.types*model.types + pair[j])*channels + mu)*cheb;
            for (int p = 0; p < cheb; ++p)
                atomicAdd(dc + dst+p, a*phi[off+p] + z*dphi[off+p]);
        }
        __syncthreads();
    }
}

} // namespace ai2pot::nep_tt
