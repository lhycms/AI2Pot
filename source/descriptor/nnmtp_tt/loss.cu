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

    template<int Degree, class T>
    static void make_plan(const Model<T>& m, int* plan, cudaStream_t stream) {
        constexpr int block = nnmtp_rt::RT_BLOCK_SIZE;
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
        using namespace nnmtp_rt;
        const auto m = in.model<T>();
        const auto b = in.batch<T>();
        constexpr int block = RT_BLOCK_SIZE;
        int* plan = schedule.data_ptr<int>();
        if constexpr (!Save)
            make_plan<RT_POLY_DEGREE>(m, plan, stream);
        const int tile = Save ? std::min(56, b.width) : rt_max_cache_neighbors(m.moments, m.bases, b.width, block/32,
                                                m.channels, in.neurons, sizeof(T), Virial);
        TORCH_CHECK(tile > 0, "nnmtp_tt: model exceeds available shared memory");
        const size_t bytes = rt_shared_bytes(m.moments, m.bases, tile, block/32,
                                             m.channels, in.neurons, sizeof(T), Virial);
        if (bytes > 48*1024)
            C10_CUDA_CHECK(cudaFuncSetAttribute(find_efv_nnmtp_rt_kernel<T, Virial, Cheb, Save>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
        find_efv_nnmtp_rt_kernel<T, Virial, Cheb, Save><<<dim3(b.atoms, in.frames), block, bytes, stream>>>(
            e.data_ptr<T>(), reinterpret_cast<T(*)[3]>(f.data_ptr<T>()),
            Virial ? v.data_ptr<T>() : nullptr, m.cheb, m.coeff, m.weights,
            in.x[HiddenBias].data_ptr<T>(), in.x[OutputWeights].data_ptr<T>(),
            in.x[Bias].data_ptr<T>(), in.neurons,
            m.moments, m.bases, m.basic, m.edges, m.products,
            m.descriptors, m.mapping, m.channels, in.frames, b.atoms, b.counts, b.ilist,
            b.degree, b.neighbors, b.r, b.types, m.types, in.x[TypeMap].data_ptr<int>(),
            b.width, tile, 0, m.rmax, m.rmin, m.q, T(zmax), T(factor),
            ck.data_ptr<T>(), dk.data_ptr<T>(), plan, saved);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

// With the complete primal adjoint already available only the tangent
// of the network and the second adjoint need to traverse the product DAG.
struct CachedSeed {
    int neurons;
    const float *saved, *w1;
    float *dw0, *db0, *dw1;

    __device__ const float* site(int i, int moments) const {
        return saved + size_t(i)*(2*moments + neurons);
    }

    __device__ void operator()(const Model<float>& model, int frame, int center, float de,
                               const float* m, const float* t, float* h, float* scratch, int i) const {
        const int tid = threadIdx.x, lane = tid % 32;
        const int n = model.descriptors;
        const int src = center * neurons, dst = (frame*model.types + center) * neurons;
        const float* w0 = model.weights + src*n;
        const float* y = site(i, model.moments) + 2*model.moments;
        float* a = scratch;
        float* b = a + neurons;
        constexpr int tile = 4;
        for (int p = tid/32*tile; p < neurons; p += blockDim.x/32*tile) {
            float dz[tile] = {};
            for (int k = lane; k < n; k += 32) {
                const float dx = t[model.mapping[k]] / model.q[k];
                #pragma unroll
                for (int j = 0; j < tile; ++j)
                    if (p+j < neurons) dz[j] += w0[(p+j)*n+k]*dx;
            }
            #pragma unroll
            for (int off = 16; off; off /= 2) {
                #pragma unroll
                for (int j = 0; j < tile; ++j)
                    dz[j] += __shfl_down_sync(0xffffffff, dz[j], off);
            }
            if (lane == 0) {
                #pragma unroll
                for (int j = 0; j < tile; ++j) {
                    const int u = p+j;
                    if (u >= neurons) break;
                    const float slope = 1.f - y[u]*y[u];
                    a[u] = w1[src+u]*slope;
                    b[u] = a[u]*(de - 2*y[u]*dz[j]);
                    atomicAdd(db0 + dst+u, b[u]);
                    atomicAdd(dw1 + dst+u, de*y[u] + slope*dz[j]);
                }
            }
        }
        __syncthreads();
        for (int k = tid; k < n; k += blockDim.x) {
            const int q = model.mapping[k];
            const float x = m[q] / model.q[k], dx = t[q] / model.q[k];
            float dh = 0;
            #pragma unroll 4
            for (int p = 0; p < neurons; ++p) {
                dh += b[p]*w0[p*n+k];
                atomicAdd(dw0 + (dst+p)*n+k, b[p]*x + a[p]*dx);
            }
            h[q] = dh / model.q[k];
        }
    }
};

// Fixed model topology allows full and tail graphs to share one plan.
Tensor graph_schedule(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                      double scale, double rmax, double rmin) {
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin, NeuralHead::MaxNeurons);
    c10::cuda::CUDAGuard guard(x[R].device());
    TORCH_CHECK(x[R].scalar_type() == at::kFloat && cheb == 8, "expected FP32 Cheb8");
    Tensor plan = at::empty({in.schedule_size}, x[Counts].options());
    NeuralHead::make_plan<7>(in.model<float>(), plan.data_ptr<int>(), c10::cuda::getCurrentCUDAStream());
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
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin, NeuralHead::MaxNeurons);
    c10::cuda::CUDAGuard guard(x[R].device());
    auto out = forward_impl<NeuralHead, true, true>(in, zmax, factor, ck, dk, 0, 0, 0, targets, schedule);
    auto gradient = [&](Field field) {
        return at::zeros({in.frames, x[field].numel()}, x[R].options());
    };
    Tensor dc = gradient(Coeff), dw = gradient(Weights), db = gradient(Bias);
    Tensor db0 = gradient(HiddenBias), dw1 = gradient(OutputWeights);
    CachedSeed seed{in.neurons, out[6].data_ptr<float>(), x[OutputWeights].data_ptr<float>(),
                    dw.data_ptr<float>(), db0.data_ptr<float>(), dw1.data_ptr<float>()};
    const size_t bytes = shared_bytes<float>(moments, channels, cheb) + 2*in.neurons*sizeof(float);
    TORCH_CHECK(bytes <= 48*1024, "nnmtp_tt: cached training exceeds shared memory");
    loss_backward_cached
        <<<dim3(in.atoms, in.frames), 256, bytes, c10::cuda::getCurrentCUDAStream()>>>(
            in.model<float>(), in.batch<float>(), out[5].data_ptr<int>(), out[2].data_ptr<float>(),
            out[3].data_ptr<float>(), out[4].numel() ? out[4].data_ptr<float>() : nullptr,
            dc.data_ptr<float>(), seed, db.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const Tensor upstream = at::full_like(out[0], 1.0/in.frames);
    return {out[0], out[1], at::matmul(upstream, dc), at::matmul(upstream, dw),
            at::matmul(upstream, db0), at::matmul(upstream, dw1), at::matmul(upstream, db)};
}

TORCH_LIBRARY(nnmtp_tt, m) {
    m.def("loss_forward", &forward<NeuralHead>);
    m.def("loss_forward_device_weights", &forward<NeuralHead, true>);
    m.def("graph_schedule", &graph_schedule);
    m.def("graph_loss", &graph_loss);
    m.def("loss_backward", &backward<NeuralHead>);
}
} // namespace ai2pot::nnmtp_tt
