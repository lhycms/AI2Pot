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

    You should have received a copy of the GNU Lesser General Public
    License along with AI2Pot. If not, see <https://www.gnu.org/licenses/>.
*/

#ifndef AI2POT_NODE_CALCULATOR
#define AI2POT_NODE_CALCULATOR

#include <torch/torch.h>
#include <ATen/ATen.h>
#include <torch/script.h>
#include <string>


class AI2PotNodeCalculator
{
public:
    AI2PotNodeCalculator() = default;

    AI2PotNodeCalculator(
        std::string pt_path,
        int node_rank);
    
    AI2PotNodeCalculator(
        std::string pt_path,
        int node_rank,
        std::string maxvol_matrix_inv_path);

    torch::autograd::variable_list predict_ef(
        const at::Tensor& binum_tensor,
        const at::Tensor& bilist_tensor,
        const at::Tensor& bnumneigh_tensor,
        const at::Tensor& bfirstneigh_tensor,
        const at::Tensor& brcs_tensor,
        const at::Tensor& btypes_tensor,
        const at::Tensor& bnghost_tensor);

    torch::autograd::variable_list predict_efv(
        const at::Tensor& binum_tensor,
        const at::Tensor& bilist_tensor,
        const at::Tensor& bnumneigh_tensor,
        const at::Tensor& bfirstneigh_tensor,
        const at::Tensor& brcs_tensor,
        const at::Tensor& btypes_tensor,
        const at::Tensor& bnghost_tensor);

    torch::autograd::variable_list predict_gamma_local(
        const at::Tensor& binum_tensor,
        const at::Tensor& bilist_tensor,
        const at::Tensor& bnumneigh_tensor,
        const at::Tensor& bfirstneigh_tensor,
        const at::Tensor& brcs_tensor,
        const at::Tensor& btypes_tensor,
        const at::Tensor& bnghost_tensor);
    
    torch::autograd::variable_list predict_gamma_global(
        const at::Tensor& binum_tensor,
        const at::Tensor& bilist_tensor,
        const at::Tensor& bnumneigh_tensor,
        const at::Tensor& bfirstneigh_tensor,
        const at::Tensor& brcs_tensor,
        const at::Tensor& btypes_tensor,
        const at::Tensor& bnghost_tensor);

    at::Tensor load_matrix_matrix_inv(std::string maxvaol_matrix_inv_path);

    const std::string get_potential_type();

    const double get_cutoff();
    
    const int* get_type_map();

    const int get_umax_num_neigh_atoms();

    const bool fit_virial();

    void construct_mlff_input(
        int nlocal,
        int *ilist,
        int *numneigh,
        int **firstneigh,
        double **x,
        int *types,
        int nghost,
        int *lmp2model_index,
        int NEIGHMASK);
    
    torch::autograd::variable_list get_mlff_input();

    void calculate_for_clmp(
        double &eng_vdwl,
        double **f,
        double *virial,
        int nlocal,
        int nghost,
        int eflag_global,
        int vflag_global);

    void calculate_local_gamma_for_clmp(double& local_gamma);

    void calculate_global_gamma_for_clmp(double& global_gamma);
    
    // 1.
    torch::jit::script::Module model;
    std::string potential_type;
    at::Tensor type_map_tensor;

    // 2.
    torch::Device device = torch::kCPU;
    torch::Dtype torch_float_dtype = torch::kFloat32;
    c10::TensorOptions cpu_int_options = c10::TensorOptions().device(torch::kCPU).dtype(torch::kInt32);
    c10::TensorOptions cpu_float_options = c10::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32);
    c10::TensorOptions int_options;
    c10::TensorOptions float_options;

    // 3.
    bool tensors_ready = false;
    int cached_nlocal = -1;
    int cached_nall = -1;

    at::Tensor binum_tensor_cpu;
    at::Tensor bilist_tensor_cpu;
    at::Tensor bnumneigh_tensor_cpu;
    at::Tensor bfirstneigh_tensor_cpu;
    at::Tensor brcs_tensor_cpu;
    at::Tensor btypes_tensor_cpu;
    at::Tensor bnghost_tensor_cpu;

    at::Tensor binum_tensor;
    at::Tensor bilist_tensor;
    at::Tensor bnumneigh_tensor;
    at::Tensor bfirstneigh_tensor;
    at::Tensor brcs_tensor;
    at::Tensor btypes_tensor;
    at::Tensor bnghost_tensor;

    // 4.
    at::Tensor maxvol_matrix_inv;
};  // class : AI2PotCalculator

#endif