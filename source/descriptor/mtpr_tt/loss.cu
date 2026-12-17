// SPDX-License-Identifier: LGPL-3.0-only
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include "../mtpr_rt/gpu/include/linearMtpRt_torch_launcher.cuh"
#include "backward.cuh"

namespace ai2pot::mtpr_tt {
using at::Tensor;
using at::TensorList;
using Results = std::vector<Tensor>;

// The same model and neighbourhood tensors are saved for backward by
// the Python autograd wrapper. No persistent cache of device pointers.
enum Field { Coeff, Linear, Bias, Q, Basic, Times, Mapping, Counts, Ilist,
             Degree, Neighbors, R, Types, TypeMap, Fields };

struct Inputs {
    TensorList x;
    int64_t frames, atoms, width, types, moments, channels, cheb, schedule_size;
    double scale, rmax, rmin;

    void check(const Tensor& t, int64_t size, bool integer = false) const {
        TORCH_CHECK(t.device() == x[R].device() && t.is_contiguous() &&
                    t.scalar_type() == (integer ? at::kInt : x[R].scalar_type()) &&
                    t.numel() == size, "mtpr_tt: incompatible tensor ", t.sizes(),
                    " on ", t.device(), ", expected ", size, " contiguous elements");
    }

    Inputs(TensorList tensors, int64_t m, int64_t mu, int64_t k, double s, double hi, double lo)
        : x(tensors), moments(m), channels(mu), cheb(k), scale(s), rmax(hi), rmin(lo) {
        TORCH_CHECK(x.size() == Fields && x[R].is_cuda() && x[R].dim() == 4 &&
                    x[R].size(3) == 3, "mtpr_tt expects CUDA coordinates [B, N, U, 3]");
        frames = x[R].size(0);
        atoms = x[R].size(1);
        width = x[R].size(2);
        types = x[TypeMap].numel();
        TORCH_CHECK(frames > 0 && frames <= 65535 && atoms > 0 && width > 0 &&
                    x[R].numel() <= INT_MAX && types > 0 && types <= 118 &&
                    moments > 0 && channels > 0 &&
                    cheb > 0 && cheb <= mtpr_rt::RT_MAX_CHEBYSHEV_SIZE && rmax > rmin,
                    "mtpr_tt: unsupported batch or model dimensions");
        TORCH_CHECK(moments <= MAX_ALPHA_MOMENTS_COUNT && channels <= MAX_NUM_MUS,
                    "mtpr_tt: model requires ", moments, " moments and ", channels,
                    " channels, but MAX_MTP_LEVEL=", MAX_MTP_LEVEL, " supports at most ",
                    MAX_ALPHA_MOMENTS_COUNT, " moments and ", MAX_NUM_MUS, " channels");
        TORCH_CHECK(frames*types*types*channels*cheb <= INT_MAX,
                    "mtpr_tt: gradient buffer exceeds 32-bit indexing");
        TORCH_CHECK(x[Basic].dim() == 2 && x[Basic].size(1) == 4 &&
                    x[Basic].size(0) <= moments && x[Times].dim() == 2 &&
                    x[Times].size(1) == 4, "mtpr_tt: invalid moment tables");
        check(x[Coeff], types*types*channels*cheb);
        check(x[Linear], x[Mapping].numel());
        check(x[Bias], types);
        check(x[Q], x[Mapping].numel());
        for (Field i : {Basic, Times, Mapping, TypeMap}) check(x[i], x[i].numel(), true);
        check(x[Counts], frames, true);
        for (Field i : {Ilist, Degree, Types}) check(x[i], frames*atoms, true);
        check(x[Neighbors], frames*atoms*width, true);
        check(x[R], frames*atoms*width*3);
        schedule_size = 5*moments + 12*x[Times].size(0) + 16;
    }

    template<class T> Model<T> model() const {
        return {x[Coeff].data_ptr<T>(), x[Linear].data_ptr<T>(), x[Q].data_ptr<T>(),
                x[Mapping].data_ptr<int>(), reinterpret_cast<int(*)[4]>(x[Basic].data_ptr<int>()),
                reinterpret_cast<int(*)[4]>(x[Times].data_ptr<int>()), int(moments),
                int(x[Basic].size(0)), int(x[Times].size(0)), int(x[Mapping].numel()),
                int(channels), int(cheb), int(types), T(rmax), T(rmin), T(scale)};
    }

    template<class T> Batch<T> batch() const {
        return {x[Counts].data_ptr<int>(), x[Ilist].data_ptr<int>(), x[Degree].data_ptr<int>(),
                x[Neighbors].data_ptr<int>(), x[Types].data_ptr<int>(),
                reinterpret_cast<T(*)[3]>(x[R].data_ptr<T>()), int(atoms), int(width)};
    }
};

// Convert predictions in place to loss derivatives. RMSE is over
// structures for E/N and V/N, over all real components for F.
template<class T>
__global__ void residuals(Batch<T> batch, T we, T wf, T wv,
                          const T* et, const T* ft, const T* vt,
                          T* e, T* f, T* v, T* loss, T* stats)
{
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

// Instantiate the common inference device code in this library. Launch it
// on the caller's stream and retain its product schedule for backward.
template<class T, bool Virial, int Cheb>
void predict(const Inputs& in, const Tensor& ck, const Tensor& dk, double zmax, double factor,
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
        Virial ? v.data_ptr<T>() : nullptr, m.cheb, m.scale, m.coeff, m.linear,
        in.x[Bias].data_ptr<T>(), m.moments, m.bases, m.basic, m.edges, m.products,
        m.descriptors, m.mapping, m.channels, in.frames, b.atoms, b.counts, b.ilist,
        b.degree, b.neighbors, b.r, b.types, m.types, in.x[TypeMap].data_ptr<int>(),
        b.width, tile, 0, m.rmax, m.rmin, m.q, T(zmax), T(factor),
        ck.data_ptr<T>(), dk.data_ptr<T>(), plan);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Results forward(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                double scale, double rmax, double rmin,
                double zmax, double factor, const Tensor& ck, const Tensor& dk,
                double we, double wf, double wv, TensorList targets)
{
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin);
    c10::cuda::CUDAGuard guard(x[R].device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    in.check(ck, 4*in.types*in.types);
    in.check(dk, 4*in.types*in.types);
    TORCH_CHECK(targets.size() == 2 || targets.size() == 3, "mtpr_tt expects EF or EFV");
    const bool virial = targets.size() == 3;
    in.check(targets[0], in.frames);
    in.check(targets[1], 3*in.frames*in.atoms);
    if (virial) in.check(targets[2], 9*in.frames);

    const auto opts = x[R].options();
    Tensor e = at::zeros({in.frames}, opts), f = at::zeros({in.frames, in.atoms, 3}, opts);
    Tensor v = at::zeros({in.frames, virial ? 9 : 0}, opts);
    Tensor loss = at::empty_like(e), stats = at::zeros({4}, opts);
    Tensor schedule = at::empty({in.schedule_size}, x[Counts].options());
    AT_DISPATCH_FLOATING_TYPES(x[R].scalar_type(), "mtpr_tt_forward", [&] {
        using T = scalar_t;
        auto launch = [&](auto with_v) {
            const auto op = cheb == 8 ? predict<T, decltype(with_v)::value, 8>
                                      : predict<T, decltype(with_v)::value, 0>;
            op(in, ck, dk, zmax, factor, schedule, e, f, v, stream);
        };
        if (virial) launch(std::true_type{});
        else launch(std::false_type{});
        residuals<T><<<in.frames, 256, 0, stream>>>(
            in.batch<T>(), T(we), T(wf), T(wv), targets[0].data_ptr<T>(), targets[1].data_ptr<T>(),
            virial ? targets[2].data_ptr<T>() : nullptr, e.data_ptr<T>(), f.data_ptr<T>(),
            virial ? v.data_ptr<T>() : nullptr, loss.data_ptr<T>(), stats.data_ptr<T>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        rmse<T><<<1, 1, 0, stream>>>(stats.data_ptr<T>(), in.frames);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return {loss, stats, e, f, v, schedule};
}

template<class T, int Cheb>
void launch_backward(const Inputs& in, const Tensor& e, const Tensor& f, const Tensor& v,
                     const Tensor& schedule, Tensor& dc, Tensor& dl, Tensor& db)
{
    const size_t bytes = shared_bytes<T>(in.moments, in.channels, in.cheb);
    if (bytes > 48*1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(loss_backward<T, Cheb>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    loss_backward<T, Cheb><<<dim3(in.atoms, in.frames), 256, bytes, c10::cuda::getCurrentCUDAStream()>>>(
        in.model<T>(), in.batch<T>(), schedule.data_ptr<int>(), e.data_ptr<T>(),
        f.data_ptr<T>(), v.numel() ? v.data_ptr<T>() : nullptr,
        dc.data_ptr<T>(), dl.data_ptr<T>(), db.data_ptr<T>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Results backward(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                 double scale, double rmax, double rmin, const Tensor& e, const Tensor& f,
                 const Tensor& v, const Tensor& schedule, const Tensor& upstream)
{
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin);
    c10::cuda::CUDAGuard guard(x[R].device());
    in.check(e, in.frames);
    in.check(f, 3*in.frames*in.atoms);
    in.check(v, v.numel() ? 9*in.frames : 0);
    in.check(schedule, in.schedule_size, true);
    in.check(upstream, in.frames);
    auto gradients = [&](Field field) {
        return at::zeros({in.frames, x[field].numel()}, x[R].options());
    };
    Tensor dc = gradients(Coeff), dl = gradients(Linear), db = gradients(Bias);
    AT_DISPATCH_FLOATING_TYPES(x[R].scalar_type(), "mtpr_tt_backward", [&] {
        auto launch = cheb == 8 ? launch_backward<scalar_t, 8> : launch_backward<scalar_t, 0>;
        launch(in, e, f, v, schedule, dc, dl, db);
    });
    return {at::matmul(upstream, dc), at::matmul(upstream, dl), at::matmul(upstream, db)};
}

TORCH_LIBRARY(mtpr_tt, m) {
    m.def("loss_forward", &forward);
    m.def("loss_backward", &backward);
}
} // namespace ai2pot::mtpr_tt
