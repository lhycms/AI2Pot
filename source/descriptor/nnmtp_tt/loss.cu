// SPDX-License-Identifier: LGPL-3.0-only
#include <ATen/ATen.h>
#include "../nnmtp/gpu/include/mtpUtilities.cuh"
#include "../nnmtp_rt/gpu/include/nnMtpRt_torch_launcher.cuh"
#include "../mtpr_tt/training.cuh"
#include "../training_tt/neural_seed.cuh"

namespace ai2pot::nnmtp_tt {
using namespace mtpr_tt;

struct NeuralHead {
    static constexpr int MaxNeurons = MAX_NUM_NEURONS;

    template<class T>
    static __device__ int index(const Model<T>& model, int k) { return model.mapping[k]; }

    template<class T>
    static __device__ T activate(T x) { return nnmtp_rt::rt_safe_tanh(x); }

    template<class T>
    static training_tt::NeuralSeed<T, NeuralHead> seed(const Inputs& in, Tensor& dw, Tensor& db0, Tensor& dw1) {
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
