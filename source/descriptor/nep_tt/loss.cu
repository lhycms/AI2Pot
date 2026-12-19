// SPDX-License-Identifier: LGPL-3.0-only
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include "../nep/gpu/include/nep_utilities.cuh"
#include "../nep_rt/gpu/include/nepRt_torch_launcher.cuh"
#include "backward.cuh"
#include "../training_tt/residuals.cuh"

namespace ai2pot::nep_tt {
using at::Tensor;
using at::TensorList;
using Results = std::vector<Tensor>;

// The same model and neighbourhood tensors are saved for backward by
// the Python autograd wrapper. No persistent cache of device pointers.
enum Field { Coeff, Weights, Bias, Q, Counts, Ilist, Degree, Neighbors, R, Types,
             TypeMap, HiddenBias, OutputWeights, Fields };

struct Inputs {
    TensorList x;
    int64_t frames, atoms, width, types, radial, angular, lmax, cheb;
    int neurons = 0;
    double rc, ac;

    void check(const Tensor& t, int64_t size, bool integer = false) const {
        TORCH_CHECK(t.device() == x[R].device() && t.is_contiguous() &&
                    t.scalar_type() == (integer ? at::kInt : x[R].scalar_type()) &&
                    t.numel() == size, "nep_tt: incompatible tensor ", t.sizes(),
                    " on ", t.device(), ", expected ", size, " contiguous elements");
    }

    Inputs(TensorList tensors, int64_t nr, int64_t na, int64_t l, int64_t k, double r, double a)
        : x(tensors), radial(nr), angular(na), lmax(l), cheb(k), rc(r), ac(a) {
        TORCH_CHECK(x.size() == Fields && x[R].is_cuda() && x[R].dim() == 4 &&
                    x[R].size(3) == 3, "nep_tt expects CUDA coordinates [B, N, U, 3]");
        frames = x[R].size(0);
        atoms = x[R].size(1);
        width = x[R].size(2);
        types = x[TypeMap].numel();
        TORCH_CHECK(frames > 0 && frames <= 65535 && atoms > 0 && width > 0 &&
                    x[R].numel() <= INT_MAX && types > 0 && types <= 118 &&
                    nr >= 0 && nr <= nep_rt::RT_MAX_RAD_BASIS &&
                    na >= 0 && na <= nep_rt::RT_MAX_ANG_BASIS &&
                    l >= 0 && l <= nep_rt::RT_L_MAX && nr + na*l > 0 &&
                    k > 0 && k <= nep_rt::RT_CHEB_MAX && rc > 0 && (na*l == 0 || ac > 0),
                    "nep_tt: unsupported batch or model dimensions");
        const int64_t n = x[HiddenBias].numel() / types;
        TORCH_CHECK(n > 0 && n <= MAX_NUM_NEURONS, "nep_tt: expected 1 to ", MAX_NUM_NEURONS,
                    " hidden neurons per type");
        neurons = int(n);
        const int64_t nc = types*types*(nr+na)*k, nw = types*n*(nr+na*l);
        TORCH_CHECK(frames*std::max(nc, nw) <= INT_MAX,
                    "nep_tt: gradient buffer exceeds 32-bit indexing");
        check(x[Coeff], nc);
        check(x[Weights], nw);
        check(x[HiddenBias], types*n);
        check(x[OutputWeights], types*n);
        check(x[Bias], types);
        check(x[Q], nr+na*l);
        check(x[TypeMap], types, true);
        check(x[Counts], frames, true);
        for (Field i : {Ilist, Degree, Types}) check(x[i], frames*atoms, true);
        check(x[Neighbors], frames*atoms*width, true);
        check(x[R], frames*atoms*width*3);
    }

    template<class T> Model<T> model() const {
        return {x[Coeff].data_ptr<T>(), x[Weights].data_ptr<T>(), x[Q].data_ptr<T>(),
                int(types), int(radial), int(angular), int(lmax), int(radial+angular*lmax),
                int(cheb), T(rc), T(ac)};
    }

    template<class T> Batch<T> batch() const {
        return {x[Counts].data_ptr<int>(), x[Ilist].data_ptr<int>(), x[Degree].data_ptr<int>(),
                x[Neighbors].data_ptr<int>(), x[Types].data_ptr<int>(),
                reinterpret_cast<T(*)[3]>(x[R].data_ptr<T>()), int(atoms), int(width)};
    }
};

template<class T, bool Virial, int Cheb>
void predict(const Inputs& in, const Tensor& ck, const Tensor& dk, double zmax, double factor,
             Tensor& e, Tensor& f, Tensor& v, cudaStream_t stream)
{
    using namespace nep_rt;
    const auto m = in.model<T>();
    const auto b = in.batch<T>();
    constexpr int block = RT_BLOCK_SIZE;
    // Fit even the largest FP64 model on devices with a 48 KiB block limit.
    int tile = std::min(RT_CACHE_NEIGHBORS, b.width);
    auto bytes = [&]() {
        return rt_shared_bytes(m.radial, m.angular, m.lmax, in.neurons, block/32,
                               tile, sizeof(T), Virial);
    };
    while (tile > 1 && bytes() > 48*1024) tile /= 2;
    find_efv_nep_rt_kernel<T, Virial, Cheb><<<dim3(b.atoms, in.frames), block, bytes(), stream>>>(
        e.data_ptr<T>(), reinterpret_cast<T(*)[3]>(f.data_ptr<T>()),
        Virial ? v.data_ptr<T>() : nullptr, m.cheb, m.radial, m.angular, m.lmax, in.neurons,
        m.coeff, m.weights, in.x[HiddenBias].data_ptr<T>(), in.x[OutputWeights].data_ptr<T>(),
        in.x[Bias].data_ptr<T>(), in.frames, b.atoms, b.counts, b.ilist, b.degree,
        b.neighbors, b.r, b.types, m.types, in.x[TypeMap].data_ptr<int>(), b.width, tile, 0,
        m.rc, m.ac, m.q, T(zmax), T(factor), ck.data_ptr<T>(), dk.data_ptr<T>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template<bool DeviceWeights>
Results forward(TensorList x, int64_t nr, int64_t na, int64_t lmax, int64_t cheb,
                double rc, double ac,
                double zmax, double factor, const Tensor& ck, const Tensor& dk,
                double we, double wf, double wv, TensorList targets)
{
    Inputs in(x, nr, na, lmax, cheb, rc, ac);
    c10::cuda::CUDAGuard guard(x[R].device());
    const auto stream = c10::cuda::getCurrentCUDAStream();
    in.check(ck, 4*in.types*in.types);
    in.check(dk, 4*in.types*in.types);
    Tensor weights;
    if constexpr (DeviceWeights) {
        TORCH_CHECK(!targets.empty(), "nep_tt expects device weights");
        weights = targets.back();
        in.check(weights, 3);
        targets = targets.slice(0, targets.size()-1);
    }
    TORCH_CHECK(targets.size() == 2 || targets.size() == 3, "nep_tt expects EF or EFV");
    const bool virial = targets.size() == 3;
    in.check(targets[0], in.frames);
    in.check(targets[1], 3*in.frames*in.atoms);
    if (virial) in.check(targets[2], 9*in.frames);

    const auto opts = x[R].options();
    Tensor e = at::zeros({in.frames}, opts), f = at::zeros({in.frames, in.atoms, 3}, opts);
    Tensor v = at::zeros({in.frames, virial ? 9 : 0}, opts);
    Tensor loss = at::empty_like(e), stats = at::zeros({4}, opts);
    AT_DISPATCH_FLOATING_TYPES(x[R].scalar_type(), "nep_tt_forward", [&] {
        using T = scalar_t;
        auto launch = [&](auto with_v) {
            const auto op = cheb == 8 ? predict<T, decltype(with_v)::value, 8>
                                      : predict<T, decltype(with_v)::value, 0>;
            op(in, ck, dk, zmax, factor, e, f, v, stream);
        };
        if (virial) launch(std::true_type{});
        else launch(std::false_type{});
        training_tt::residuals<T><<<in.frames, 256, 0, stream>>>(
            in.batch<T>(), T(we), T(wf), T(wv), targets[0].data_ptr<T>(), targets[1].data_ptr<T>(),
            virial ? targets[2].data_ptr<T>() : nullptr, e.data_ptr<T>(), f.data_ptr<T>(),
            virial ? v.data_ptr<T>() : nullptr, loss.data_ptr<T>(), stats.data_ptr<T>(),
            DeviceWeights ? weights.data_ptr<T>() : nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        training_tt::rmse<T><<<1, 1, 0, stream>>>(stats.data_ptr<T>(), in.frames);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return {loss, stats, e, f, v};
}

template<class T, int Cheb, bool Wide = false>
void launch_backward(const Inputs& in, const Tensor& e, const Tensor& f, const Tensor& v,
                     Tensor& dc, Tensor& dw, Tensor& db0, Tensor& dw1, Tensor& db)
{
    const auto m = in.model<T>();
    const size_t bytes = shared_bytes<T, Wide ? 96 : Tile<T>>(m.descriptors, m.angular, m.lmax,
                                         m.radial+m.angular, in.neurons, m.cheb);
    training_tt::NeuralSeed<T, Head> seed{in.neurons, in.x[HiddenBias].data_ptr<T>(),
        in.x[OutputWeights].data_ptr<T>(), dw.data_ptr<T>(), db0.data_ptr<T>(), dw1.data_ptr<T>()};
    loss_backward<T, Cheb, Wide><<<dim3(in.atoms, in.frames), 256, bytes, c10::cuda::getCurrentCUDAStream()>>>(
        m, in.batch<T>(), e.data_ptr<T>(), f.data_ptr<T>(), v.numel() ? v.data_ptr<T>() : nullptr,
        dc.data_ptr<T>(), seed, db.data_ptr<T>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Results backward(TensorList x, int64_t nr, int64_t na, int64_t lmax, int64_t cheb,
                 double rc, double ac, const Tensor& e, const Tensor& f,
                 const Tensor& v, const Tensor& upstream)
{
    Inputs in(x, nr, na, lmax, cheb, rc, ac);
    c10::cuda::CUDAGuard guard(x[R].device());
    in.check(e, in.frames);
    in.check(f, 3*in.frames*in.atoms);
    in.check(v, v.numel() ? 9*in.frames : 0);
    in.check(upstream, in.frames);
    auto gradients = [&](Field field) {
        return at::zeros({in.frames, x[field].numel()}, x[R].options());
    };
    Tensor dc = gradients(Coeff), dw = gradients(Weights), db = gradients(Bias);
    Tensor db0 = gradients(HiddenBias), dw1 = gradients(OutputWeights);
    AT_DISPATCH_FLOATING_TYPES(x[R].scalar_type(), "nep_tt_backward", [&] {
        auto launch = cheb == 8 ? launch_backward<scalar_t, 8> : launch_backward<scalar_t, 0>;
        if constexpr (std::is_same_v<scalar_t, float>) {
            if (cheb == 8 && nr == 4 && na == 4 && lmax == 4 && in.width > 64)
                launch = launch_backward<float, 8, true>;
        }
        launch(in, e, f, v, dc, dw, db0, dw1, db);
    });
    return {at::matmul(upstream, dc), at::matmul(upstream, dw), at::matmul(upstream, db0),
            at::matmul(upstream, dw1), at::matmul(upstream, db)};
}

TORCH_LIBRARY(nep_tt, m) {
    m.def("loss_forward", &forward<false>);
    m.def("loss_forward_device_weights", &forward<true>);
    m.def("loss_backward", &backward);
}
} // namespace ai2pot::nep_tt
