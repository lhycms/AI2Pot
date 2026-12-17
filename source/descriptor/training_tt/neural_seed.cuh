// SPDX-License-Identifier: LGPL-3.0-only
#pragma once
#include <cuda_runtime.h>

namespace ai2pot::training_tt {

// Differentiate de * E + dE[direction] at each site. The second term
// carries the force and virial residuals through both layers and tanh.
template<class T, class Head>
struct NeuralSeed {
    int neurons;
    const T *b0, *w1;
    T *dw0, *db0, *dw1;

    template<class Model>
    __device__ void operator()(const Model& model, int frame, int center, T de,
                               const T* m, const T* t, T* g, T* h, T* scratch) const {
        const int tid = threadIdx.x, lane = tid % 32;
        const int n = model.descriptors;
        const int src = center * neurons, dst = (frame*model.types + center) * neurons;
        const T* w0 = model.weights + src*n;
        T* a = scratch;
        T* b = a + neurons;
        // Match the warp reduction order of the RT forward pass.
        for (int p = tid/32; p < neurons; p += blockDim.x/32) {
            T z = 0, dz = 0;
            for (int k = lane; k < n; k += 32) {
                const int q = Head::index(model, k);
                const T w = w0[p*n+k];
                z += w * (m[q] / model.q[k]);
                dz += w * (t[q] / model.q[k]);
            }
            for (int offset = 16; offset; offset /= 2) {
                z += __shfl_down_sync(0xffffffff, z, offset);
                dz += __shfl_down_sync(0xffffffff, dz, offset);
            }
            if (lane == 0) {
                const T y = Head::activate(z + b0[src+p]);
                const T slope = T(1) - y*y;
                a[p] = w1[src+p] * slope;
                b[p] = a[p] * (de - 2*y*dz);
                atomicAdd(db0 + dst+p, b[p]);
                atomicAdd(dw1 + dst+p, de*y + slope*dz);
            }
        }
        __syncthreads();
        // Adjoints of the tangent and value respectively. Consecutive
        // lanes read and accumulate consecutive entries of the same row.
        for (int k = tid; k < n; k += blockDim.x) {
            const int q = Head::index(model, k);
            const T x = m[q] / model.q[k], dx = t[q] / model.q[k];
            T dg = 0, dh = 0;
            for (int p = 0; p < neurons; ++p) {
                const T w = w0[p*n+k];
                dg += a[p] * w;
                dh += b[p] * w;
                atomicAdd(dw0 + (dst+p)*n+k, b[p]*x + a[p]*dx);
            }
            g[q] = dg / model.q[k];
            h[q] = dh / model.q[k];
        }
    }
};

} // namespace ai2pot::training_tt
