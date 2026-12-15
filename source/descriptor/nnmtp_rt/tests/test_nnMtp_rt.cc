/*
    Copyright 2026 Hanyu Liu

    SPDX-License-Identifier: LGPL-3.0-only

    This file is part of AI2Pot.

    AI2Pot is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as
    published by the Free Software Foundation, version 3 of the License.

    AI2Pot is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public License
    along with AI2Pot. If not, see <https://www.gnu.org/licenses/>.
*/

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../../nnmtp/include/mtpParam.h"
#include "../../nnmtp/include/nnMtpOp_cpu.h"
#include "../include/nnMtpRt_cuda.h"


namespace {

template <typename T>
struct TestInputs {
    torch::Tensor coeffs;
    torch::Tensor w0;
    torch::Tensor b0;
    torch::Tensor w1;
    torch::Tensor type_bias;
    torch::Tensor alpha_index_basic;
    torch::Tensor alpha_index_times;
    torch::Tensor alpha_moment_mapping;
    torch::Tensor binum;
    torch::Tensor bilist;
    torch::Tensor bnumneigh;
    torch::Tensor bfirstneigh;
    torch::Tensor brcs;
    torch::Tensor btypes;
    torch::Tensor type_map;
    torch::Tensor q_scaler;
    torch::Tensor zbl_cks;
    torch::Tensor zbl_dks;
};

template <typename T>
torch::TensorOptions float_options()
{
    if (std::is_same<T, float>::value)
        return torch::TensorOptions().dtype(torch::kFloat32);
    return torch::TensorOptions().dtype(torch::kFloat64);
}


torch::TensorOptions int_options()
{
    return torch::TensorOptions().dtype(torch::kInt32);
}


template <typename T>
TestInputs<T> make_inputs(int mtp_level,
                          int batch_size,
                          int natoms_pad,
                          int umax_num_neigh_atoms,
                          int ntypes,
                          int chebyshev_size,
                          int num_neurons,
                          int forced_num_neigh = 0)
{
    ai2pot::nnmtp::MtpParam mtp_param(mtp_level);

    const int num_coeffs = ntypes * ntypes * mtp_param.nmus() * chebyshev_size;
    const int alpha_basic_count = mtp_param.alpha_index_basic_count();
    const int alpha_times_count = mtp_param.alpha_index_times_count();
    const int alpha_scalar_moments = mtp_param.alpha_scalar_moments();

    auto fopts = float_options<T>();
    auto iopts = int_options();

    torch::manual_seed(20261212);

    TestInputs<T> inputs;

    inputs.coeffs = (torch::rand({num_coeffs}, fopts) - 0.5) * 0.02;
    inputs.w0 = (torch::rand({ntypes, num_neurons, alpha_scalar_moments}, fopts) - 0.5) * 0.2;
    inputs.b0 = (torch::rand({ntypes, num_neurons}, fopts) - 0.5) * 0.2;
    inputs.w1 = (torch::rand({ntypes, num_neurons}, fopts) - 0.5) * 0.2;
    inputs.type_bias = (torch::rand({ntypes}, fopts) - 0.5) * 0.2;
    inputs.q_scaler = torch::ones({alpha_scalar_moments}, fopts);

    inputs.alpha_index_basic = torch::from_blob(
        (void*)mtp_param.alpha_index_basic(),
        {alpha_basic_count, 4},
        iopts).clone();
    inputs.alpha_index_times = torch::from_blob(
        (void*)mtp_param.alpha_index_times(),
        {alpha_times_count, 4},
        iopts).clone();
    inputs.alpha_moment_mapping = torch::from_blob(
        (void*)mtp_param.alpha_moment_mapping(),
        {alpha_scalar_moments},
        iopts).clone();

    inputs.binum = torch::full({batch_size}, natoms_pad, iopts);
    inputs.bilist = torch::arange(natoms_pad, iopts)
                    .reshape({1, natoms_pad})
                    .repeat({batch_size, 1})
                    .contiguous();
    inputs.bnumneigh = torch::zeros({batch_size, natoms_pad}, iopts);
    inputs.bfirstneigh = torch::zeros({batch_size, natoms_pad, umax_num_neigh_atoms}, iopts);
    inputs.brcs = torch::zeros({batch_size, natoms_pad, umax_num_neigh_atoms, 3}, fopts);
    inputs.btypes = torch::randint(0, ntypes, {batch_size, natoms_pad}, iopts);
    inputs.type_map = torch::arange(1, ntypes + 1, iopts);

    auto bnumneigh_acc = inputs.bnumneigh.template accessor<int, 2>();
    auto bfirstneigh_acc = inputs.bfirstneigh.template accessor<int, 3>();
    auto brcs_acc = inputs.brcs.template accessor<T, 4>();

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> udist(0.0, 1.0);

    for (int ib=0; ib<batch_size; ib++) {
        for (int ia=0; ia<natoms_pad; ia++) {
            int num_neigh = (forced_num_neigh > 0)
                            ? std::min(forced_num_neigh, umax_num_neigh_atoms - 1)
                            : 1 + (ia % (umax_num_neigh_atoms - 1));
            bnumneigh_acc[ib][ia] = num_neigh;
            for (int jj=0; jj<num_neigh; jj++) {
                int neigh = (ia + 1 + jj) % natoms_pad;
                bfirstneigh_acc[ib][ia][jj] = neigh;

                double x = udist(rng) - 0.5;
                double y = udist(rng) - 0.5;
                double z = udist(rng) - 0.5;
                double norm = std::sqrt(x*x + y*y + z*z);
                double dist = 1.2 + 3.5 * udist(rng);
                brcs_acc[ib][ia][jj][0] = (T)(dist * x / norm);
                brcs_acc[ib][ia][jj][1] = (T)(dist * y / norm);
                brcs_acc[ib][ia][jj][2] = (T)(dist * z / norm);
            }
        }
    }

    inputs.zbl_cks = torch::empty({0}, fopts);
    inputs.zbl_dks = torch::empty({0}, fopts);

    return inputs;
}


template <typename T>
void compare_tensor(const torch::Tensor& cpu_tensor,
                    const torch::Tensor& cuda_tensor,
                    double rtol,
                    double atol,
                    const std::string& name)
{
    torch::Tensor cpu_ref = cpu_tensor.to(torch::kCPU).to(float_options<T>());
    torch::Tensor cuda_ref = cuda_tensor.to(torch::kCPU).to(float_options<T>());

    bool close = torch::allclose(cpu_ref, cuda_ref, rtol, atol, false);
    if (!close) {
        torch::Tensor diff = (cpu_ref - cuda_ref).abs();
        std::cout << name << " max abs diff = " << diff.max().item<double>() << std::endl;
        std::cout << name << " max rel diff = "
                  << (diff / (cpu_ref.abs() + 1e-12)).max().item<double>() << std::endl;
    }
    EXPECT_TRUE(close) << name << " mismatch";
}


template <typename T>
void run_efv_case(int mtp_level,
                  int ntypes,
                  int chebyshev_size,
                  int num_neurons,
                  double rtol,
                  double atol,
                  bool with_zbl,
                  int natoms_pad_override = 0,
                  int umax_num_neigh_atoms_override = 0,
                  int forced_num_neigh = 0,
                  bool reorder_basic = false)
{
    const int batch_size = 2;
    const int natoms_pad = (natoms_pad_override > 0) ? natoms_pad_override : 5;
    const int umax_num_neigh_atoms = (umax_num_neigh_atoms_override > 0)
                                     ? umax_num_neigh_atoms_override : 6;
    const int nghost = 0;
    const double rmax = 5.0;
    const double rmin = 0.5;
    const double zbl_rmax = with_zbl ? 1.0 : 0.0;
    const double zbl_typewise_factor = 0.7;

    torch::NoGradGuard no_grad;

    TestInputs<T> inputs = make_inputs<T>(mtp_level,
                                          batch_size,
                                          natoms_pad,
                                          umax_num_neigh_atoms,
                                          ntypes,
                                          chebyshev_size,
                                          num_neurons,
                                          forced_num_neigh);
    if (reorder_basic) {
        // Same shape, different polynomial coefficients for the x/y terms.
        auto x = inputs.alpha_index_basic[1].clone();
        inputs.alpha_index_basic[1].copy_(inputs.alpha_index_basic[2]);
        inputs.alpha_index_basic[2].copy_(x);
    }
    inputs.binum = inputs.binum.contiguous();
    inputs.bilist = inputs.bilist.contiguous();
    inputs.bnumneigh = inputs.bnumneigh.contiguous();
    inputs.bfirstneigh = inputs.bfirstneigh.contiguous();
    inputs.brcs = inputs.brcs.contiguous();
    inputs.btypes = inputs.btypes.contiguous();

    if (with_zbl) {
        std::vector<double> cks = {0.18175, 0.50986, 0.28022, 0.02817};
        std::vector<double> dks = {3.1998, 0.94229, 0.4029, 0.20162};
        auto cks_tensor = torch::empty({ntypes * ntypes * 4}, float_options<T>());
        auto dks_tensor = torch::empty({ntypes * ntypes * 4}, float_options<T>());
        auto cks_acc = cks_tensor.template accessor<T, 1>();
        auto dks_acc = dks_tensor.template accessor<T, 1>();
        for (int ii=0; ii<ntypes*ntypes; ii++) {
            for (int jj=0; jj<4; jj++) {
                cks_acc[ii*4 + jj] = (T)cks[jj];
                dks_acc[ii*4 + jj] = (T)dks[jj];
            }
        }
        inputs.zbl_cks = cks_tensor;
        inputs.zbl_dks = dks_tensor;
    }

    ai2pot::nnmtp::MtpParam mtp_param(mtp_level);
    const int moments_count = mtp_param.alpha_moments_count();
    const int nmus = mtp_param.nmus();

    auto cpu_out = ai2pot::nnmtp::NNMtpToEFVOpCPU(
        chebyshev_size,
        inputs.coeffs,
        inputs.w0,
        inputs.b0,
        inputs.w1,
        inputs.type_bias,
        moments_count,
        inputs.alpha_index_basic,
        inputs.alpha_index_times,
        inputs.alpha_moment_mapping,
        nmus,
        inputs.binum,
        inputs.bilist,
        inputs.bnumneigh,
        inputs.bfirstneigh,
        inputs.brcs,
        inputs.btypes,
        inputs.type_map,
        nghost,
        rmax,
        rmin,
        inputs.q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        inputs.zbl_cks,
        inputs.zbl_dks);

    if (!torch::cuda::is_available())
        GTEST_SKIP();

    inputs.coeffs = inputs.coeffs.cuda();
    inputs.w0 = inputs.w0.cuda();
    inputs.b0 = inputs.b0.cuda();
    inputs.w1 = inputs.w1.cuda();
    inputs.type_bias = inputs.type_bias.cuda();
    inputs.alpha_index_basic = inputs.alpha_index_basic.cuda();
    inputs.alpha_index_times = inputs.alpha_index_times.cuda();
    inputs.alpha_moment_mapping = inputs.alpha_moment_mapping.cuda();
    inputs.binum = inputs.binum.cuda();
    inputs.bilist = inputs.bilist.cuda();
    inputs.bnumneigh = inputs.bnumneigh.cuda();
    inputs.bfirstneigh = inputs.bfirstneigh.cuda();
    inputs.brcs = inputs.brcs.cuda();
    inputs.btypes = inputs.btypes.cuda();
    inputs.type_map = inputs.type_map.cuda();
    inputs.q_scaler = inputs.q_scaler.cuda();
    inputs.zbl_cks = inputs.zbl_cks.cuda();
    inputs.zbl_dks = inputs.zbl_dks.cuda();

    std::vector<torch::Tensor> cuda_out = ai2pot::nnmtp_rt::NNMtpToEFVOpCUDA_RT(
        chebyshev_size,
        inputs.coeffs,
        inputs.w0,
        inputs.b0,
        inputs.w1,
        inputs.type_bias,
        num_neurons,
        moments_count,
        inputs.alpha_index_basic,
        inputs.alpha_index_times,
        inputs.alpha_moment_mapping,
        nmus,
        inputs.binum,
        inputs.bilist,
        inputs.bnumneigh,
        inputs.bfirstneigh,
        inputs.brcs,
        inputs.btypes,
        inputs.type_map,
        nghost,
        rmax,
        rmin,
        inputs.q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        inputs.zbl_cks,
        inputs.zbl_dks);

    ASSERT_EQ(cpu_out.size(), 3u);
    ASSERT_EQ(cuda_out.size(), 3u);

    compare_tensor<T>(cpu_out[0], cuda_out[0], rtol, atol, "energy");
    compare_tensor<T>(cpu_out[1], cuda_out[1], rtol, atol, "force");
    compare_tensor<T>(cpu_out[2], cuda_out[2], rtol, atol, "virial");

    // EF path
    auto cpu_ef = ai2pot::nnmtp::NNMtpToEFOpCPU(
        chebyshev_size,
        inputs.coeffs.cpu(),
        inputs.w0.cpu(),
        inputs.b0.cpu(),
        inputs.w1.cpu(),
        inputs.type_bias.cpu(),
        moments_count,
        inputs.alpha_index_basic.cpu(),
        inputs.alpha_index_times.cpu(),
        inputs.alpha_moment_mapping.cpu(),
        nmus,
        inputs.binum.cpu(),
        inputs.bilist.cpu(),
        inputs.bnumneigh.cpu(),
        inputs.bfirstneigh.cpu(),
        inputs.brcs.cpu(),
        inputs.btypes.cpu(),
        inputs.type_map.cpu(),
        nghost,
        rmax,
        rmin,
        inputs.q_scaler.cpu(),
        zbl_rmax,
        zbl_typewise_factor,
        inputs.zbl_cks.cpu(),
        inputs.zbl_dks.cpu());

    std::vector<torch::Tensor> cuda_ef = ai2pot::nnmtp_rt::NNMtpToEFOpCUDA_RT(
        chebyshev_size,
        inputs.coeffs,
        inputs.w0,
        inputs.b0,
        inputs.w1,
        inputs.type_bias,
        num_neurons,
        moments_count,
        inputs.alpha_index_basic,
        inputs.alpha_index_times,
        inputs.alpha_moment_mapping,
        nmus,
        inputs.binum,
        inputs.bilist,
        inputs.bnumneigh,
        inputs.bfirstneigh,
        inputs.brcs,
        inputs.btypes,
        inputs.type_map,
        nghost,
        rmax,
        rmin,
        inputs.q_scaler,
        zbl_rmax,
        zbl_typewise_factor,
        inputs.zbl_cks,
        inputs.zbl_dks);

    ASSERT_EQ(cpu_ef.size(), 2u);
    ASSERT_EQ(cuda_ef.size(), 2u);

    compare_tensor<T>(cpu_ef[0], cuda_ef[0], rtol, atol, "energy_ef");
    compare_tensor<T>(cpu_ef[1], cuda_ef[1], rtol, atol, "force_ef");
}

}   // namespace


TEST(NNMtpRtTest, EFVLevel16Float)
{
    run_efv_case<float>(16, 2, 8, 30, 1e-4, 1e-5, false);
}

TEST(NNMtpRtTest, EFVLevel20Float)
{
    run_efv_case<float>(20, 2, 8, 30, 1e-4, 1e-5, false);
}

TEST(NNMtpRtTest, EFVLevel16Double)
{
    run_efv_case<double>(16, 2, 8, 30, 1e-9, 1e-11, false);
}

TEST(NNMtpRtTest, EFVLevel20Double)
{
    run_efv_case<double>(20, 2, 8, 30, 1e-9, 1e-11, false);
}

TEST(NNMtpRtTest, EFVLevel16FloatZBL)
{
    run_efv_case<float>(16, 2, 8, 30, 1e-4, 1e-5, true);
}

TEST(NNMtpRtTest, EFVLevel16FloatDenseNeighbors)
{
    // Exercise multiple tiles of the shared neighbor cache.
    run_efv_case<float>(16, 2, 8, 30, 1e-4, 1e-5, false, 80, 80, 70);
}

TEST(NNMtpRtTest, PolynomialCacheAndTail)
{
    // Exercise a 40-neighbor tile followed by a single neighbor.
    run_efv_case<float>(16, 2, 8, 33, 1e-4, 1e-5, false, 48, 48, 41);
}

TEST(NNMtpRtTest, NoncanonicalBasicOrder)
{
    run_efv_case<float>(16, 2, 8, 33, 1e-4, 1e-5, false, 16, 16, 12, true);
}
