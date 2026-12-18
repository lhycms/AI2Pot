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

    template<int Degree, class T>
    static void make_plan(const Model<T>& m, int* plan, cudaStream_t stream) {
        constexpr int block = mtpr_rt::RT_BLOCK_SIZE;
        const bool compact = m.moments >= 128 && m.moments <= 1024;
        mtp_schedule::build_schedule_rt_kernel<Degree>
            <<<1, block, (m.moments+block+1)*sizeof(int), stream>>>(
                compact, m.moments, m.bases, m.edges, m.basic, m.products, plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // Instantiate the common inference device code in this library. Launch it
    // on the caller's stream and retain its product schedule for backward.
    template<class T, bool Virial, int Cheb>
    static void predict(const Inputs& in, const Tensor& ck, const Tensor& dk, double zmax, double factor,
                 Tensor& schedule, Tensor& e, Tensor& f, Tensor& v, cudaStream_t stream)
    {
        launch<T, Virial, Cheb, false>(in, ck, dk, zmax, factor, schedule, e, f, v, stream, nullptr);
    }

    template<bool Virial>
    static void predict_cached(const Inputs& in, const Tensor& ck, const Tensor& dk, double zmax,
                               double factor, Tensor& schedule, Tensor& e, Tensor& f, Tensor& v,
                               cudaStream_t stream, Tensor& saved)
    {
        launch<float, Virial, 8, true>(in, ck, dk, zmax, factor, schedule, e, f, v, stream,
                                      saved.data_ptr<float>());
    }

    template<class T, bool Virial, int Cheb, bool Save>
    static void launch(const Inputs& in, const Tensor& ck, const Tensor& dk, double zmax, double factor,
                       Tensor& schedule, Tensor& e, Tensor& f, Tensor& v, cudaStream_t stream, T* saved)
    {
        using namespace mtpr_rt;
        const auto m = in.model<T>();
        const auto b = in.batch<T>();
        constexpr int block = RT_BLOCK_SIZE;
        int* plan = schedule.data_ptr<int>();
        if constexpr (!Save)
            make_plan<RT_POLY_DEGREE>(m, plan, stream);
        const int tile = std::min(RT_CACHE_NEIGHBORS, b.width);
        const size_t bytes = rt_shared_bytes(m.moments, m.bases, m.cheb, tile,
                                             block/32, m.channels, sizeof(T), Virial);
        find_efv_rt_kernel<T, Virial, Cheb, Save><<<dim3(b.atoms, in.frames), block, bytes, stream>>>(
            e.data_ptr<T>(), reinterpret_cast<T(*)[3]>(f.data_ptr<T>()),
            Virial ? v.data_ptr<T>() : nullptr, m.cheb, m.scale, m.coeff, m.weights,
            in.x[Bias].data_ptr<T>(), m.moments, m.bases, m.basic, m.edges, m.products,
            m.descriptors, m.mapping, m.channels, in.frames, b.atoms, b.counts, b.ilist,
            b.degree, b.neighbors, b.r, b.types, m.types, in.x[TypeMap].data_ptr<int>(),
            b.width, tile, 0, m.rmax, m.rmin, m.q, T(zmax), T(factor),
            ck.data_ptr<T>(), dk.data_ptr<T>(), plan, saved);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

struct CachedSeed {
    const float* saved;
    float* dw;

    __device__ const float* site(int i, int moments) const {
        return saved + size_t(i)*2*moments;
    }

    // g already includes the entire reverse moment chain. Seed only h
    // from the linear head, then let the shared kernel propagate it.
    __device__ void operator()(const Model<float>& model, int frame, int, float de,
                               const float* m, const float* t, float* h, float*, int) const {
        for (int s = threadIdx.x; s < model.descriptors; s += blockDim.x) {
            const int q = model.mapping[s];
            h[q] = de * (model.weights[s] / model.q[s]);
            atomicAdd(dw + frame*model.descriptors+s, (de*m[q] + t[q]) / model.q[s]);
        }
    }
};

// Fixed model topology allows full and tail graphs to share one plan.
Tensor graph_schedule(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                      double scale, double rmax, double rmin) {
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin, LinearHead::MaxNeurons);
    c10::cuda::CUDAGuard guard(x[R].device());
    TORCH_CHECK(x[R].scalar_type() == at::kFloat && cheb == 8, "expected FP32 Cheb8");
    Tensor plan = at::empty({in.schedule_size}, x[Counts].options());
    LinearHead::make_plan<mtpr_rt::RT_POLY_DEGREE>(in.model<float>(), plan.data_ptr<int>(), c10::cuda::getCurrentCUDAStream());
    return plan;
}

// Reserve register capacity for three resident cached blocks.
__global__ __launch_bounds__(256, 3)
void loss_backward_cached(Model<float> model, Batch<float> batch, const int* schedule,
                          const float* de, const float* df, const float* dv,
                          float* dc, CachedSeed seed, float* db) {
    loss_backward_impl<float, 8, CachedSeed, true>(model, batch, schedule, de, df, dv, dc, seed, db);
}

// One call retains the site state only until the current mean-loss
// gradients have been computed. Keep weighted eager autograd unchanged.
Results graph_loss(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                   double scale, double rmax, double rmin, double zmax, double factor,
                   const Tensor& ck, const Tensor& dk, TensorList targets, const Tensor& schedule) {
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin, LinearHead::MaxNeurons);
    c10::cuda::CUDAGuard guard(x[R].device());
    auto out = forward_impl<LinearHead, true, true>(in, zmax, factor, ck, dk, 0, 0, 0, targets, schedule);
    auto gradient = [&](Field field) {
        return at::zeros({in.frames, x[field].numel()}, x[R].options());
    };
    Tensor dc = gradient(Coeff), dw = gradient(Weights), db = gradient(Bias);
    CachedSeed seed{out[6].data_ptr<float>(), dw.data_ptr<float>()};
    const size_t bytes = shared_bytes<float>(moments, channels, cheb);
    TORCH_CHECK(bytes <= 48*1024, "mtpr_tt: cached training exceeds shared memory");
    loss_backward_cached
        <<<dim3(in.atoms, in.frames), 256, bytes, c10::cuda::getCurrentCUDAStream()>>>(
            in.model<float>(), in.batch<float>(), out[5].data_ptr<int>(), out[2].data_ptr<float>(),
            out[3].data_ptr<float>(), out[4].numel() ? out[4].data_ptr<float>() : nullptr,
            dc.data_ptr<float>(), seed, db.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const Tensor upstream = at::full_like(out[0], 1.0/in.frames);
    return {out[0], out[1], at::matmul(upstream, dc), at::matmul(upstream, dw),
            at::matmul(upstream, db)};
}

TORCH_LIBRARY(mtpr_tt, m) {
    m.def("graph_schedule", &graph_schedule);
    m.def("graph_loss", &graph_loss);
    m.def("loss_forward", &forward<LinearHead>);
    m.def("loss_forward_device_weights", &forward<LinearHead, true>);
    m.def("loss_backward", &backward<LinearHead>);
}
} // namespace ai2pot::mtpr_tt
