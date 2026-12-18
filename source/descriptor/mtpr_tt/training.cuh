// SPDX-License-Identifier: LGPL-3.0-only
#pragma once
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include "backward.cuh"
#include "../training_tt/residuals.cuh"

namespace ai2pot::mtpr_tt {
using at::Tensor;
using at::TensorList;
using Results = std::vector<Tensor>;

// The same model and neighbourhood tensors are saved for backward by
// the Python autograd wrapper. No persistent cache of device pointers.
enum Field { Coeff, Weights, Bias, Q, Basic, Times, Mapping, Counts, Ilist,
             Degree, Neighbors, R, Types, TypeMap, Fields, HiddenBias = Fields, OutputWeights, NeuralFields };

struct Inputs {
    TensorList x;
    int64_t frames, atoms, width, types, moments, channels, cheb, schedule_size;
    int neurons = 0;
    double scale, rmax, rmin;

    void check(const Tensor& t, int64_t size, bool integer = false) const {
        TORCH_CHECK(t.device() == x[R].device() && t.is_contiguous() &&
                    t.scalar_type() == (integer ? at::kInt : x[R].scalar_type()) &&
                    t.numel() == size, "mtpr_tt: incompatible tensor ", t.sizes(),
                    " on ", t.device(), ", expected ", size, " contiguous elements");
    }

    Inputs(TensorList tensors, int64_t m, int64_t mu, int64_t k, double s, double hi, double lo,
           int max_neurons)
        : x(tensors), moments(m), channels(mu), cheb(k), scale(s), rmax(hi), rmin(lo) {
        TORCH_CHECK(x.size() == (max_neurons ? NeuralFields : Fields) && x[R].is_cuda() && x[R].dim() == 4 &&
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
        if (max_neurons) {
            const int64_t n = x[HiddenBias].numel() / types;
            TORCH_CHECK(n > 0 && n <= max_neurons, "nnmtp_tt: expected 1 to ", max_neurons,
                        " hidden neurons per type");
            neurons = int(n);
            check(x[HiddenBias], types*n);
            check(x[OutputWeights], types*n);
            TORCH_CHECK(x[Mapping].numel() <= INT_MAX / (frames*types*n),
                        "nnmtp_tt: gradient buffer exceeds 32-bit indexing");
            check(x[Weights], types*n*x[Mapping].numel());
        } else {
            check(x[Weights], x[Mapping].numel());
        }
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
        return {x[Coeff].data_ptr<T>(), x[Weights].data_ptr<T>(), x[Q].data_ptr<T>(),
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

template<class Head, bool DeviceWeights, bool SaveTraining>
Results forward_impl(const Inputs& in, double zmax, double factor, const Tensor& ck, const Tensor& dk,
                     double we, double wf, double wv, TensorList targets, Tensor schedule)
{
    const auto x = in.x;
    const auto cheb = in.cheb;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    in.check(ck, 4*in.types*in.types);
    in.check(dk, 4*in.types*in.types);
    // Graph replay varies the three loss weights without a host sync.
    Tensor weights;
    if constexpr (DeviceWeights) {
        TORCH_CHECK(!targets.empty(), "mtpr_tt expects device weights");
        weights = targets.back();
        in.check(weights, 3);
        targets = targets.slice(0, targets.size()-1);
    }
    TORCH_CHECK(targets.size() == 2 || targets.size() == 3, "mtpr_tt expects EF or EFV");
    const bool virial = targets.size() == 3;
    in.check(targets[0], in.frames);
    in.check(targets[1], 3*in.frames*in.atoms);
    if (virial) in.check(targets[2], 9*in.frames);

    const auto opts = x[R].options();
    Tensor e = at::zeros({in.frames}, opts), f = at::zeros({in.frames, in.atoms, 3}, opts);
    Tensor v = at::zeros({in.frames, virial ? 9 : 0}, opts);
    Tensor loss = at::empty_like(e), stats = at::zeros({4}, opts);
    if constexpr (SaveTraining) in.check(schedule, in.schedule_size, true);
    else schedule = at::empty({in.schedule_size}, x[Counts].options());
    Tensor saved;
    if constexpr (SaveTraining) {
        TORCH_CHECK(x[R].scalar_type() == at::kFloat && cheb == 8,
                    "cached NNMTP training requires FP32 and 8 Chebyshev terms");
        saved = at::empty({in.frames, in.atoms, 2*in.moments + in.neurons}, opts);
        const auto predict = virial ? Head::template predict_cached<true>
                                    : Head::template predict_cached<false>;
        predict(in, ck, dk, zmax, factor, schedule, e, f, v, stream, saved);
    }
    AT_DISPATCH_FLOATING_TYPES(x[R].scalar_type(), "mtpr_tt_forward", [&] {
        using T = scalar_t;
        if constexpr (!SaveTraining) {
            auto launch = [&](auto with_v) {
                const auto op = cheb == 8 ? Head::template predict<T, decltype(with_v)::value, 8>
                                          : Head::template predict<T, decltype(with_v)::value, 0>;
                op(in, ck, dk, zmax, factor, schedule, e, f, v, stream);
            };
            if (virial) launch(std::true_type{});
            else launch(std::false_type{});
        }
        training_tt::residuals<T><<<in.frames, 256, 0, stream>>>(
            in.batch<T>(), T(we), T(wf), T(wv), targets[0].data_ptr<T>(), targets[1].data_ptr<T>(),
            virial ? targets[2].data_ptr<T>() : nullptr, e.data_ptr<T>(), f.data_ptr<T>(),
            virial ? v.data_ptr<T>() : nullptr, loss.data_ptr<T>(), stats.data_ptr<T>(),
            DeviceWeights ? weights.data_ptr<T>() : nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        training_tt::rmse<T><<<1, 1, 0, stream>>>(stats.data_ptr<T>(), in.frames);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    if constexpr (SaveTraining) return {loss, stats, e, f, v, schedule, saved};
    return {loss, stats, e, f, v, schedule};
}

template<class Head, bool DeviceWeights = false>
Results forward(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                double scale, double rmax, double rmin,
                double zmax, double factor, const Tensor& ck, const Tensor& dk,
                double we, double wf, double wv, TensorList targets)
{
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin, Head::MaxNeurons);
    c10::cuda::CUDAGuard guard(x[R].device());
    return forward_impl<Head, DeviceWeights, false>(in, zmax, factor, ck, dk, we, wf, wv, targets, {});
}

template<class T, int Cheb, class Seed>
void launch_backward(const Inputs& in, const Tensor& e, const Tensor& f, const Tensor& v,
                     const Tensor& schedule, Tensor& dc, Seed seed, Tensor& db)
{
    const size_t bytes = shared_bytes<T>(in.moments, in.channels, in.cheb) + 2*in.neurons*sizeof(T);
    if (bytes > 48*1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(loss_backward<T, Cheb, Seed>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    loss_backward<T, Cheb, Seed><<<dim3(in.atoms, in.frames), 256, bytes, c10::cuda::getCurrentCUDAStream()>>>(
        in.model<T>(), in.batch<T>(), schedule.data_ptr<int>(), e.data_ptr<T>(),
        f.data_ptr<T>(), v.numel() ? v.data_ptr<T>() : nullptr,
        dc.data_ptr<T>(), seed, db.data_ptr<T>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<class Head>
Results backward(TensorList x, int64_t moments, int64_t channels, int64_t cheb,
                 double scale, double rmax, double rmin, const Tensor& e, const Tensor& f,
                 const Tensor& v, const Tensor& schedule, const Tensor& upstream)
{
    Inputs in(x, moments, channels, cheb, scale, rmax, rmin, Head::MaxNeurons);
    c10::cuda::CUDAGuard guard(x[R].device());
    in.check(e, in.frames);
    in.check(f, 3*in.frames*in.atoms);
    in.check(v, v.numel() ? 9*in.frames : 0);
    in.check(schedule, in.schedule_size, true);
    in.check(upstream, in.frames);
    auto gradients = [&](Field field) {
        return at::zeros({in.frames, x[field].numel()}, x[R].options());
    };
    Tensor dc = gradients(Coeff), dw = gradients(Weights), db = gradients(Bias);
    Tensor db0, dw1;
    if constexpr (Head::MaxNeurons > 0) {
        db0 = gradients(HiddenBias);
        dw1 = gradients(OutputWeights);
    }
    AT_DISPATCH_FLOATING_TYPES(x[R].scalar_type(), "mtpr_tt_backward", [&] {
        auto seed = Head::template seed<scalar_t>(in, dw, db0, dw1);
        if (cheb == 8) launch_backward<scalar_t, 8>(in, e, f, v, schedule, dc, seed, db);
        else launch_backward<scalar_t, 0>(in, e, f, v, schedule, dc, seed, db);
    });
    Results result{at::matmul(upstream, dc), at::matmul(upstream, dw)};
    if constexpr (Head::MaxNeurons > 0) {
        result.push_back(at::matmul(upstream, db0));
        result.push_back(at::matmul(upstream, dw1));
    }
    result.push_back(at::matmul(upstream, db));
    return result;
}

} // namespace ai2pot::mtpr_tt
