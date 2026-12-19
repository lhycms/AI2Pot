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

#include "../../nep/include/nepOp_cpu.h"
#include "../include/nepRt_cuda.h"


namespace {

template <typename T>
struct TestInputs {
    torch::Tensor coeffs;
    torch::Tensor w0;
    torch::Tensor b0;
    torch::Tensor w1;
    torch::Tensor type_bias;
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
TestInputs<T> make_inputs(int n_radial_basis,
                          int n_angular_basis,
                          int l_max,
                          int chebyshev_size,
                          int num_neurons,
                          int batch_size,
                          int natoms_pad,
                          int umax_num_neigh_atoms,
                          int ntypes,
                          int forced_num_neigh = 0)
{
    const int num_basis = n_radial_basis + n_angular_basis;
    const int num_desc = n_radial_basis + n_angular_basis * l_max;

    auto fopts = float_options<T>();
    auto iopts = int_options();

    torch::manual_seed(20261212);

    TestInputs<T> inputs;

    inputs.coeffs = (torch::rand({ntypes*ntypes*num_basis*chebyshev_size}, fopts) - 0.5) * 0.02;
    inputs.w0 = (torch::rand({ntypes*num_desc*num_neurons}, fopts) - 0.5) * 0.2;
    inputs.b0 = (torch::rand({ntypes*num_neurons}, fopts) - 0.5) * 0.2;
    inputs.w1 = (torch::rand({ntypes*num_neurons}, fopts) - 0.5) * 0.2;
    inputs.type_bias = (torch::rand({ntypes}, fopts) - 0.5) * 0.2;
    inputs.q_scaler = torch::ones({num_desc}, fopts) * 1.5;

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
                double dist = 1.2 + 3.3 * udist(rng);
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
void run_efv_case(int n_radial_basis,
                  int n_angular_basis,
                  int l_max,
                  int chebyshev_size,
                  int num_neurons,
                  int ntypes,
                  double rtol,
                  double atol,
                  bool with_zbl,
                  int natoms_pad_override = 0,
                  int umax_num_neigh_atoms_override = 0,
                  int forced_num_neigh = 0,
                  double rmax_radial_override = 0.0,
                  double rmax_angular_override = 0.0)
{
    const int batch_size = 2;
    const int natoms_pad = (natoms_pad_override > 0) ? natoms_pad_override : 5;
    const int umax_num_neigh_atoms = (umax_num_neigh_atoms_override > 0)
                                     ? umax_num_neigh_atoms_override : 6;
    const int nghost = 0;
    const double rmax_radial = (rmax_radial_override > 0.0) ? rmax_radial_override : 5.0;
    const double rmax_angular = (rmax_angular_override > 0.0) ? rmax_angular_override : 4.0;
    const double zbl_rmax = with_zbl ? 1.0 : 0.0;
    const double zbl_typewise_factor = 0.7;

    torch::NoGradGuard no_grad;

    TestInputs<T> inputs = make_inputs<T>(n_radial_basis,
                                          n_angular_basis,
                                          l_max,
                                          chebyshev_size,
                                          num_neurons,
                                          batch_size,
                                          natoms_pad,
                                          umax_num_neigh_atoms,
                                          ntypes,
                                          forced_num_neigh);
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

    auto cpu_out = ai2pot::nep::NepToEFVOpCPU(
        chebyshev_size,
        n_radial_basis,
        n_angular_basis,
        l_max,
        inputs.coeffs,
        inputs.w0,
        inputs.b0,
        inputs.w1,
        inputs.type_bias,
        inputs.binum,
        inputs.bilist,
        inputs.bnumneigh,
        inputs.bfirstneigh,
        inputs.brcs,
        inputs.btypes,
        inputs.type_map,
        nghost,
        rmax_radial,
        rmax_angular,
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

    std::vector<torch::Tensor> cuda_out = ai2pot::nep_rt::NepToEFVOpCUDA_RT(
        chebyshev_size,
        n_radial_basis,
        n_angular_basis,
        l_max,
        inputs.coeffs,
        inputs.w0,
        inputs.b0,
        inputs.w1,
        inputs.type_bias,
        inputs.binum,
        inputs.bilist,
        inputs.bnumneigh,
        inputs.bfirstneigh,
        inputs.brcs,
        inputs.btypes,
        inputs.type_map,
        nghost,
        rmax_radial,
        rmax_angular,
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
    auto cpu_ef = ai2pot::nep::NepToEFOpCPU(
        chebyshev_size,
        n_radial_basis,
        n_angular_basis,
        l_max,
        inputs.coeffs.cpu(),
        inputs.w0.cpu(),
        inputs.b0.cpu(),
        inputs.w1.cpu(),
        inputs.type_bias.cpu(),
        inputs.binum.cpu(),
        inputs.bilist.cpu(),
        inputs.bnumneigh.cpu(),
        inputs.bfirstneigh.cpu(),
        inputs.brcs.cpu(),
        inputs.btypes.cpu(),
        inputs.type_map.cpu(),
        nghost,
        rmax_radial,
        rmax_angular,
        inputs.q_scaler.cpu(),
        zbl_rmax,
        zbl_typewise_factor,
        inputs.zbl_cks.cpu(),
        inputs.zbl_dks.cpu());

    std::vector<torch::Tensor> cuda_ef = ai2pot::nep_rt::NepToEFOpCUDA_RT(
        chebyshev_size,
        n_radial_basis,
        n_angular_basis,
        l_max,
        inputs.coeffs,
        inputs.w0,
        inputs.b0,
        inputs.w1,
        inputs.type_bias,
        inputs.binum,
        inputs.bilist,
        inputs.bnumneigh,
        inputs.bfirstneigh,
        inputs.brcs,
        inputs.btypes,
        inputs.type_map,
        nghost,
        rmax_radial,
        rmax_angular,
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


TEST(NepRtTest, EFVDefaultFloat)
{
    // Matches the hyperparameters used by test/models/nep/test_nep.py.
    run_efv_case<float>(6, 4, 4, 8, 30, 2, 1e-4, 1e-5, false);
}

TEST(NepRtTest, EFVDefaultDouble)
{
    run_efv_case<double>(6, 4, 4, 8, 30, 2, 1e-9, 1e-11, false);
}

TEST(NepRtTest, EFVCheckpointLikeFloat)
{
    // Matches lightning_logs/nep: 7 radial, 5 angular, l_max 4, cheb 9.
    run_efv_case<float>(7, 5, 4, 9, 30, 2, 1e-4, 1e-5, false);
}

TEST(NepRtTest, EFVSmallLmaxFloat)
{
    run_efv_case<float>(4, 3, 2, 8, 30, 2, 1e-4, 1e-5, false);
}

TEST(NepRtTest, EFVDefaultFloatZBL)
{
    run_efv_case<float>(6, 4, 4, 8, 30, 2, 1e-4, 1e-5, true);
}

TEST(NepRtTest, EFVDefaultFloatDenseNeighbors)
{
    run_efv_case<float>(6, 4, 4, 8, 30, 2, 1e-4, 1e-5, false, 80, 80, 70);
}

TEST(NepRtTest, EFVWideAngularFloat)
{
    // rmax_angular > rmax_radial: neighbours beyond the radial cutoff must be
    // skipped entirely, including the angular contributions.
    run_efv_case<float>(6, 4, 4, 8, 30, 2, 1e-4, 1e-5, false,
                        0, 0, 0, 4.0, 5.0);
}

TEST(NepRtTest, EFVMixedCutoffsAcrossCacheBoundary)
{
    // 12 channels span several blocks' worth of work. Exercise both cached
    // and tail neighbours, including entries outside each physical cutoff.
    run_efv_case<float>(7, 5, 4, 8, 30, 3, 1e-4, 1e-5, false,
                        72, 72, 65, 4.0, 3.0);
}

TEST(NepRtTest, EFVUnevenChannelsDouble)
{
    // Non-warp-aligned channel counts and the generic Chebyshev path.
    run_efv_case<double>(5, 4, 3, 9, 30, 3, 1e-9, 1e-11, false,
                         40, 40, 33, 3.5, 4.5);
}

TEST(NepRtTest, FirstOrderHarmonicsAndPartialNeuronTile)
{
    // B00 is implicit for the derivatives of the three linear harmonics.
    run_efv_case<double>(5, 3, 1, 8, 33, 2, 1e-9, 1e-11, false);
}
