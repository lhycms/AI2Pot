// SPDX-License-Identifier: LGPL-3.0-only
#include <ATen/ATen.h>
#include "../nnmtp/gpu/include/mtpUtilities.cuh"
#include "../nnmtp_rt/gpu/include/nnMtpRt_torch_launcher.cuh"
#include "../mtpr_tt/training.cuh"

namespace ai2pot::nnmtp_tt {
using namespace mtpr_tt;

// Differentiate de * E + dE[direction] at each site. The second term
// carries the force and virial residuals through both layers and tanh.
template<class T>
struct NeuralSeed {
    int neurons;
    const T *b0, *w1;
    T *dw0, *db0, *dw1;

    __device__ void operator()(const Model<T>& model, int frame, int center, T de,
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
                const int q = model.mapping[k];
                const T w = w0[p*n+k];
                z += w * (m[q] / model.q[k]);
                dz += w * (t[q] / model.q[k]);
            }
            for (int offset = 16; offset; offset /= 2) {
                z += __shfl_down_sync(0xffffffff, z, offset);
                dz += __shfl_down_sync(0xffffffff, dz, offset);
            }
            if (lane == 0) {
                const T y = nnmtp_rt::rt_safe_tanh(z + b0[src+p]);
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
            const int q = model.mapping[k];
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

struct NeuralHead {
    static constexpr int MaxNeurons = MAX_NUM_NEURONS;

    template<class T>
    static NeuralSeed<T> seed(const Inputs& in, Tensor& dw, Tensor& db0, Tensor& dw1) {
        return {in.neurons, in.x[HiddenBias].data_ptr<T>(), in.x[OutputWeights].data_ptr<T>(),
                dw.data_ptr<T>(), db0.data_ptr<T>(), dw1.data_ptr<T>()};
    }

    // Instantiate the common inference device code in this library. Launch it
    // on the caller's stream and retain its product schedule for backward.
    template<class T, bool Virial, int Cheb>
    static void predict(const Inputs& in, const Tensor& ck, const Tensor& dk, double zmax, double factor,
                 Tensor& schedule, Tensor& e, Tensor& f, Tensor& v, cudaStream_t stream)
    {
        using namespace nnmtp_rt;
        const auto m = in.model<T>();
        const auto b = in.batch<T>();
        constexpr int block = RT_BLOCK_SIZE;
        int* plan = schedule.data_ptr<int>();
        const bool compact = m.moments >= 128 && m.moments <= 1024;
        mtp_schedule::build_schedule_rt_kernel<RT_POLY_DEGREE>
            <<<1, block, (m.moments+block+1)*sizeof(int), stream>>>(
                compact, m.moments, m.bases, m.edges, m.basic, m.products, plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int tile = rt_max_cache_neighbors(m.moments, m.bases, b.width, block/32,
                                                m.channels, in.neurons, sizeof(T), Virial);
        TORCH_CHECK(tile > 0, "nnmtp_tt: model exceeds available shared memory");
        const size_t bytes = rt_shared_bytes(m.moments, m.bases, tile, block/32,
                                             m.channels, in.neurons, sizeof(T), Virial);
        if (bytes > 48*1024)
            C10_CUDA_CHECK(cudaFuncSetAttribute(find_efv_nnmtp_rt_kernel<T, Virial, Cheb>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
        find_efv_nnmtp_rt_kernel<T, Virial, Cheb><<<dim3(b.atoms, in.frames), block, bytes, stream>>>(
            e.data_ptr<T>(), reinterpret_cast<T(*)[3]>(f.data_ptr<T>()),
            Virial ? v.data_ptr<T>() : nullptr, m.cheb, m.coeff, m.weights,
            in.x[HiddenBias].data_ptr<T>(), in.x[OutputWeights].data_ptr<T>(),
            in.x[Bias].data_ptr<T>(), in.neurons,
            m.moments, m.bases, m.basic, m.edges, m.products,
            m.descriptors, m.mapping, m.channels, in.frames, b.atoms, b.counts, b.ilist,
            b.degree, b.neighbors, b.r, b.types, m.types, in.x[TypeMap].data_ptr<int>(),
            b.width, tile, 0, m.rmax, m.rmin, m.q, T(zmax), T(factor),
            ck.data_ptr<T>(), dk.data_ptr<T>(), plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

TORCH_LIBRARY(nnmtp_tt, m) {
    m.def("loss_forward", &forward<NeuralHead>);
    m.def("loss_backward", &backward<NeuralHead>);
}
} // namespace ai2pot::nnmtp_tt
