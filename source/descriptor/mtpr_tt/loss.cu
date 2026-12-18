// SPDX-License-Identifier: LGPL-3.0-only
#include <ATen/ATen.h>
#include "../mtpr/gpu/include/mtp_utilities.cuh"
#include "../mtpr_rt/gpu/include/linearMtpRt_torch_launcher.cuh"
#include "training.cuh"

namespace ai2pot::mtpr_tt {

template<class T>
struct LinearSeed {
    T* dw;

    __device__ void operator()(const Model<T>& model, int frame, int, T de,
                               const T* m, const T* t, T* g, T* h, T*) const {
        for (int s = threadIdx.x; s < model.descriptors; s += blockDim.x) {
            const int q = model.mapping[s];
            g[q] = model.weights[s] / model.q[s];
            h[q] = de * g[q];
            atomicAdd(dw + frame*model.descriptors+s, (de*m[q] + t[q]) / model.q[s]);
        }
    }
};

struct LinearHead {
    static constexpr int MaxNeurons = 0;

    template<class T>
    static LinearSeed<T> seed(const Inputs&, Tensor& dw, Tensor&, Tensor&) {
        return {dw.data_ptr<T>()};
    }

    // Instantiate the common inference device code in this library. Launch it
    // on the caller's stream and retain its product schedule for backward.
    template<class T, bool Virial, int Cheb>
    static void predict(const Inputs& in, const Tensor& ck, const Tensor& dk, double zmax, double factor,
                 Tensor& schedule, Tensor& e, Tensor& f, Tensor& v, cudaStream_t stream)
    {
        using namespace mtpr_rt;
        const auto m = in.model<T>();
        const auto b = in.batch<T>();
        constexpr int block = RT_BLOCK_SIZE;
        int* plan = schedule.data_ptr<int>();
        const bool compact = m.moments >= 128 && m.moments <= 1024;
        mtp_schedule::build_schedule_rt_kernel<RT_POLY_DEGREE>
            <<<1, block, (m.moments+block+1)*sizeof(int), stream>>>(
                compact, m.moments, m.bases, m.edges, m.basic, m.products, plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int tile = std::min(RT_CACHE_NEIGHBORS, b.width);
        const size_t bytes = rt_shared_bytes(m.moments, m.bases, m.cheb, tile,
                                             block/32, m.channels, sizeof(T), Virial);
        find_efv_rt_kernel<T, Virial, Cheb><<<dim3(b.atoms, in.frames), block, bytes, stream>>>(
            e.data_ptr<T>(), reinterpret_cast<T(*)[3]>(f.data_ptr<T>()),
            Virial ? v.data_ptr<T>() : nullptr, m.cheb, m.scale, m.coeff, m.weights,
            in.x[Bias].data_ptr<T>(), m.moments, m.bases, m.basic, m.edges, m.products,
            m.descriptors, m.mapping, m.channels, in.frames, b.atoms, b.counts, b.ilist,
            b.degree, b.neighbors, b.r, b.types, m.types, in.x[TypeMap].data_ptr<int>(),
            b.width, tile, 0, m.rmax, m.rmin, m.q, T(zmax), T(factor),
            ck.data_ptr<T>(), dk.data_ptr<T>(), plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

TORCH_LIBRARY(mtpr_tt, m) {
    m.def("loss_forward", &forward<LinearHead>);
    m.def("loss_forward_device_weights", &forward<LinearHead, true>);
    m.def("loss_backward", &backward<LinearHead>);
}
} // namespace ai2pot::mtpr_tt
