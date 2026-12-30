// SPDX-License-Identifier: LGPL-3.0-only
// One-frame EFV mean loss. Keep the general TT API and its autograd path intact.
#include <ATen/ATen.h>
#include "../mtpr/gpu/include/mtp_utilities.cuh"
#include "../mtpr_rt/gpu/include/linearMtpRt_torch_launcher.cuh"
#include "../mtpr_tt/training.cuh"

namespace ai2pot::mtpr_evo {
using namespace mtpr_tt;

struct SiteSeed {
    const float* saved;
    float* dw;

    __device__ const float* site(int i, int moments) const {
        return saved + size_t(i)*2*moments;
    }

    __device__ void operator()(const Model<float>& model, int, int, float de,
                               const float* m, const float* t, float* h, float*, int) const {
        for (int s = threadIdx.x; s < model.descriptors; s += blockDim.x) {
            const int q = model.mapping[s];
            h[q] = de * (model.weights[s] / model.q[s]);
            atomicAdd(dw+s, (de*m[q]+t[q]) / model.q[s]);
        }
    }
};

__global__ __launch_bounds__(256, 3)
void backward_frame(Model<float> model, Batch<float> batch, const int* plan,
                    const float* de, const float* df, const float* dv,
                    float* dc, SiteSeed seed, float* db) {
    loss_backward_impl<float, 8, SiteSeed, true>(model, batch, plan, de, df, dv, dc, seed, db);
}

// A single block reduces real atoms, irrespective of padding and ilist order.
// The mean across frames is the identity, so dc, dw and db need no GEMV.
__global__ void residuals_frame(Batch<float> batch, const float* weights,
                                const float* et, const float* ft, const float* vt,
                                float* e, float* f, float* v, float* metrics) {
    const int n = batch.counts[0], tid = threadIdx.x;
    const float inv = 1.f / n;
    float fs = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const int idx = 3 * batch.ilist[i];
        #pragma unroll
        for (int k = idx; k < idx+3; ++k) {
            const float d = f[k] - ft[k];
            fs += d*d;
            f[k] = (2*weights[1] / (3.f*n)) * d;
        }
    }
    __shared__ float partial[8];
    for (int i = 16; i; i /= 2) fs += __shfl_down_sync(0xffffffff, fs, i);
    if (tid%32 == 0) partial[tid/32] = fs;
    __syncthreads();
    if (tid == 0) {
        fs = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) fs += partial[i];
        fs /= 3.f*n;
        const float de = (*e - *et) * inv;
        *e = 2*weights[0]*de*inv;
        float vs = 0;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const float dv = (v[i]-vt[i])*inv;
            vs += dv*dv;
            v[i] = 2*weights[2]*dv / (9.f*n);
        }
        vs /= 9.f;
        metrics[0] = weights[0]*de*de + weights[1]*fs + weights[2]*vs;
        metrics[1] = fabsf(de);
        metrics[2] = sqrtf(fs);
        metrics[3] = sqrtf(vs);
    }
}

Results frame_loss(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                   double scale, double rmax, double rmin, double zmax, double factor,
                   const Tensor& ck, const Tensor& dk, TensorList targets, const Tensor& plan) {
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin, 0);
    c10::cuda::CUDAGuard guard(x[R].device());
    TORCH_CHECK(in.frames == 1 && cheb == 8 && x[R].scalar_type() == at::kFloat &&
                targets.size() == 4, "mtpr_evo: expected one FP32 Cheb8 EFV frame");
    in.check(ck, 4*in.types*in.types);
    in.check(dk, 4*in.types*in.types);
    in.check(plan, in.schedule_size, true);
    in.check(targets[0], 1);
    in.check(targets[1], 3*in.atoms);
    in.check(targets[2], 9);
    in.check(targets[3], 3);
    const auto m = in.model<float>();
    const auto b = in.batch<float>();
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const int tile = std::min(64, b.width);
    constexpr int block = mtpr_rt::RT_BLOCK_SIZE;
    const auto fw = mtpr_rt::rt_shared_bytes(m.moments, m.bases, 8, tile,
                                               block/32, m.channels, sizeof(float), true);
    const auto bw = shared_bytes<float>(moments, channels, cheb);
    TORCH_CHECK(fw <= 48*1024 && bw <= 48*1024, "mtpr_evo: shared memory limit exceeded");

    const int64_t nc = x[Coeff].numel(), nw = x[Weights].numel(), nb = x[Bias].numel();
    // One zero fill for all atomic accumulation destinations.
    Tensor storage = at::zeros({nc+nw+nb+10+3*in.atoms}, x[R].options());
    Tensor dc = storage.narrow(0, 0, nc), dw = storage.narrow(0, nc, nw);
    Tensor db = storage.narrow(0, nc+nw, nb);
    Tensor metrics = at::empty({4}, x[R].options());
    Tensor saved = at::empty({in.atoms, 2*moments}, x[R].options());
    float* e = storage.data_ptr<float>() + nc+nw+nb;
    float* v = e+1;
    float* f = v+9;
    mtpr_rt::find_efv_rt_kernel<float, true, 8, true><<<b.atoms, block, fw, stream>>>(
        e, reinterpret_cast<float(*)[3]>(f), v, 8, m.scale, m.coeff, m.weights,
        x[Bias].data_ptr<float>(), m.moments, m.bases, m.basic, m.edges, m.products,
        m.descriptors, m.mapping, m.channels, 1, b.atoms, b.counts, b.ilist,
        b.degree, b.neighbors, b.r, b.types, m.types, x[TypeMap].data_ptr<int>(),
        b.width, tile, 0, m.rmax, m.rmin, m.q, float(zmax), float(factor),
        ck.data_ptr<float>(), dk.data_ptr<float>(), plan.data_ptr<int>(), saved.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    residuals_frame<<<1, 256, 0, stream>>>(b, targets[3].data_ptr<float>(),
        targets[0].data_ptr<float>(), targets[1].data_ptr<float>(), targets[2].data_ptr<float>(),
        e, f, v, metrics.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    SiteSeed seed{saved.data_ptr<float>(), dw.data_ptr<float>()};
    backward_frame<<<b.atoms, 256, bw, stream>>>(m, b, plan.data_ptr<int>(), e, f, v,
        dc.data_ptr<float>(), seed, db.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {metrics.narrow(0, 0, 1), metrics.narrow(0, 1, 3), dc, dw, db};
}

TORCH_LIBRARY(mtpr_evo, m) {
    m.def("frame_loss", &frame_loss);
}
} // namespace ai2pot::mtpr_evo
