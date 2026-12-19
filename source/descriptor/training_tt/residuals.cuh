// SPDX-License-Identifier: LGPL-3.0-only
#pragma once
#include <cuda_runtime.h>

namespace ai2pot::training_tt {

// Convert predictions in place to loss derivatives. RMSE is over
// structures for E/N and V/N, over all real components for F.
template<class T, class Batch>
__global__ void residuals(Batch batch, T we, T wf, T wv,
                          const T* et, const T* ft, const T* vt,
                          T* e, T* f, T* v, T* loss, T* stats,
                          const T* weights = nullptr)
{
    if (weights) {
        we = weights[0];
        wf = weights[1];
        wv = weights[2];
    }
    const int b = blockIdx.x, tid = threadIdx.x, n = batch.counts[b];
    __shared__ T sum[256];
    T fs = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const int idx = b*batch.atoms + batch.ilist[b*batch.atoms+i];
        for (int a = 3*idx; a < 3*idx+3; ++a) {
            const T d = f[a] - ft[a];
            fs += d*d;
            f[a] = (2*wf / (3*T(n))) * d;
        }
    }
    sum[tid] = fs;
    __syncthreads();
    for (int step = blockDim.x/2; step; step /= 2) {
        if (tid < step) sum[tid] += sum[tid+step];
        __syncthreads();
    }
    if (tid == 0) {
        const T de = (e[b] - et[b]) / n;
        e[b] = 2*we*de / n;
        T vs = 0;
        if (v) {
            for (int a = b*9; a < b*9+9; ++a) {
                const T dv = (v[a] - vt[a]) / n;
                vs += dv*dv;
                v[a] = 2*wv*dv / (9*T(n));
            }
        }
        loss[b] = we*de*de + wf*sum[0]/(3*T(n)) + wv*vs/9;
        atomicAdd(stats, de*de);
        atomicAdd(stats+1, sum[0]);
        atomicAdd(stats+2, vs);
        atomicAdd(stats+3, T(n));
    }
}

template<class T>
__global__ void rmse(T* stats, int frames)
{
    stats[0] = sqrt(stats[0] / frames);
    stats[1] = sqrt(stats[1] / (3*stats[3]));
    stats[2] = sqrt(stats[2] / (9*T(frames)));
}

} // namespace ai2pot::training_tt
