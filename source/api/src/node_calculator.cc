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

#include <torch/torch.h>
#include <ATen/ATen.h>
#include <torch/serialize.h>
#include <c10/cuda/CUDAFunctions.h>

#include "../include/node_calculator.h"


AI2PotNodeCalculator::AI2PotNodeCalculator(
    std::string pt_path,
    int node_rank)
{
    // Step 0.
    torch::jit::getExecutorMode() = false;
    if (torch::cuda::is_available()) {
        this->device = torch::Device(torch::kCUDA, node_rank);
        c10::cuda::set_device(this->device.index());
    }

    // Step 1.
    this->model = torch::jit::load(pt_path);
    this->model.to(this->device);
    this->model.eval();

    this->int_options = c10::TensorOptions().device(this->device).dtype(torch::kInt32);
    this->float_options = c10::TensorOptions().device(this->device).dtype(this->torch_float_dtype);

    // Step 2.
    if (model.hasattr("mtp_level") && model.hasattr("num_neurons"))
        this->potential_type = "AI2POT-NNMTP";
    else if (model.hasattr("mtp_level"))
        this->potential_type = "AI2POT-MTP";
    else if (model.hasattr("rmax_radial"))
        this->potential_type = "AI2POT-NEP";
    else
        this->potential_type = "AI2Pot-custom";
}


AI2PotNodeCalculator::AI2PotNodeCalculator(
    std::string pt_path,
    int node_rank,
    std::string maxvol_matrix_path)
{
    // Step 0.
    torch::jit::getExecutorMode() = false;
    if (torch::cuda::is_available()) {
        this->device = torch::Device(torch::kCUDA, node_rank);
        c10::cuda::set_device(this->device.index());
    }

    // Step 1.
    this->model = torch::jit::load(pt_path);
    this->model.to(this->device);
    this->model.eval();

    this->int_options = c10::TensorOptions().device(this->device).dtype(torch::kInt32);
    this->float_options = c10::TensorOptions().device(this->device).dtype(this->torch_float_dtype);

    // Step 2.
    if (model.hasattr("mtp_level") && model.hasattr("num_neurons"))
        this->potential_type = "AI2POT-NNMTP";
    else if (model.hasattr("mtp_level"))
        this->potential_type = "AI2POT-MTP";
    else if (model.hasattr("rmax_radial"))
        this->potential_type = "AI2POT-NEP";
    else
        this->potential_type = "AI2Pot-custom";
    
    // Step 3.
    this->maxvol_matrix_inv = this->load_matrix_matrix_inv(maxvol_matrix_path);
}


torch::autograd::variable_list AI2PotNodeCalculator::predict_ef(
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& bnghost_tensor)
{
    c10::intrusive_ptr<c10::ivalue::Tuple> output = this->model.get_method("predict_ef")(
        {
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor,
            btypes_tensor,
            bnghost_tensor
        }).toTuple();
    
    at::Tensor betot_tensor = output->elements()[0].toTensor();
    at::Tensor bforce_tensor = output->elements()[1].toTensor();

    return {betot_tensor, bforce_tensor};
}


torch::autograd::variable_list AI2PotNodeCalculator::predict_efv(
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& bnghost_tensor)
{
    c10::intrusive_ptr<c10::ivalue::Tuple> output = this->model.get_method("predict_efv")(
        {
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor,
            btypes_tensor,
            bnghost_tensor
        }).toTuple();
    
    at::Tensor betot_tensor = output->elements()[0].toTensor();
    at::Tensor bforce_tensor = output->elements()[1].toTensor();
    at::Tensor bvirial_tensor = output->elements()[2].toTensor();

    return {betot_tensor, bforce_tensor, bvirial_tensor};
}


torch::autograd::variable_list AI2PotNodeCalculator::predict_gamma_global(
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& bnghost_tensor)
{
    at::Tensor bgamma_structure_tensor = this->model.get_method("predict_gamma_global")(
        {
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor,
            btypes_tensor,
            bnghost_tensor,
            this->maxvol_matrix_inv
        }).toTensor();
    
    return {bgamma_structure_tensor};
}


torch::autograd::variable_list AI2PotNodeCalculator::predict_gamma_local(
    const at::Tensor& binum_tensor,
    const at::Tensor& bilist_tensor,
    const at::Tensor& bnumneigh_tensor,
    const at::Tensor& bfirstneigh_tensor,
    const at::Tensor& brcs_tensor,
    const at::Tensor& btypes_tensor,
    const at::Tensor& bnghost_tensor)
{
    c10::intrusive_ptr<c10::ivalue::Tuple> output = this->model.get_method("predict_gamma_local")(
        {
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor,
            btypes_tensor,
            bnghost_tensor,
            this->maxvol_matrix_inv
        }).toTuple();
    
    at::Tensor bgamma_structures_tensor = output->elements()[0].toTensor();
    at::Tensor bgamma_atoms_tensor = output->elements()[1].toTensor();

    return {bgamma_structures_tensor};
}


at::Tensor AI2PotNodeCalculator::load_matrix_matrix_inv(std::string maxvol_matrix_inv_path)
{
    std::ifstream input(maxvol_matrix_inv_path, std::ios::binary);

    std::vector<char> buffer(
        (std::istreambuf_iterator<char>(input)),
        std::istreambuf_iterator<char>()
    );
    auto data = torch::pickle_load(buffer);
    return data.toTensor().to(this->torch_float_dtype).to(this->device);
}


const std::string AI2PotNodeCalculator::get_potential_type() {
    return this->potential_type;
}


const double AI2PotNodeCalculator::get_cutoff() {
    if (this->potential_type == "AI2Pot-MTP")
        return this->model.attr("rmax").toDouble();
    else if (this->potential_type == "AI2Pot-NEP")
        return this->model.attr("rmax_radial").toDouble();
    else if (this->potential_type == "AI2Pot-NNMTP")
        return this->model.attr("rmax").toDouble();
    else
        return this->model.attr("rmax").toDouble();
}


const int* AI2PotNodeCalculator::get_type_map() {
    this->type_map_tensor = this->model.attr("type_map_tensor")
                                .toTensor()
                                .to(this->cpu_int_options)
                                .contiguous();
    int *type_map = this->type_map_tensor.data_ptr<int>();

    return type_map;
}


const int AI2PotNodeCalculator::get_umax_num_neigh_atoms() {
    return this->model.attr("umax_num_neigh_atoms").toInt();
}


const bool AI2PotNodeCalculator::fit_virial() {
    return this->model.attr("fit_virial").toBool();
}


void AI2PotNodeCalculator::construct_mlff_input(
    int nlocal,
    int *ilist,
    int *numneigh,
    int **firstneigh,
    double **x,
    int *types,
    int nghost,
    int *lmp2model_index,
    int NEIGHMASK)
{
    int nall = nlocal + nghost;
    int umax_num_neigh_atoms = this->get_umax_num_neigh_atoms();

    // 1. Malloc tensors
    if ( !this->tensors_ready || (nlocal != this->cached_nall) || (nall != this->cached_nall) ) {
        // 1.1. CPU tensors
        this->binum_tensor_cpu = torch::empty({1}, cpu_int_options);
        this->bilist_tensor_cpu = torch::empty({1, nlocal}, cpu_int_options);
        this->bnumneigh_tensor_cpu = torch::empty({1, nlocal}, cpu_int_options);
        this->bfirstneigh_tensor_cpu = torch::empty({1, nlocal, umax_num_neigh_atoms}, cpu_int_options);
        this->brcs_tensor_cpu = torch::empty({1, nlocal, umax_num_neigh_atoms, 3}, cpu_float_options);
        this->btypes_tensor_cpu = torch::empty({1, nall}, cpu_int_options);
        this->bnghost_tensor_cpu = torch::empty({1}, cpu_int_options);

        // 1.2. GPU tensors
        this->binum_tensor = torch::empty({1}, this->int_options);
        this->bilist_tensor = torch::empty({1, nlocal}, this->int_options);
        this->bnumneigh_tensor = torch::empty({1, nlocal}, this->int_options);
        this->bfirstneigh_tensor = torch::empty({1, nlocal, umax_num_neigh_atoms}, this->int_options);
        this->brcs_tensor = torch::empty({1, nlocal, umax_num_neigh_atoms, 3}, this->float_options);
        this->btypes_tensor = torch::empty({1, nall}, this->int_options);
        this->bnghost_tensor = torch::empty({1}, this->int_options);

        // 1.3. Cached variable
        this->tensors_ready = true;
        this->cached_nlocal = nlocal;
        this->cached_nall = nall;
    }

    // 2. Assign tensor on GPU
    int *inum_cpu_ptr = binum_tensor_cpu.data_ptr<int>();
    int *ilist_cpu = bilist_tensor_cpu.data_ptr<int>();
    int *numneigh_cpu = bnumneigh_tensor_cpu.data_ptr<int>();
    int *firstneigh_cpu = bfirstneigh_tensor_cpu.data_ptr<int>();
    float *rcs_cpu = brcs_tensor_cpu.data_ptr<float>();
    int *types_cpu = btypes_tensor_cpu.data_ptr<int>();
    int *nghost_cpu_ptr = bnghost_tensor_cpu.data_ptr<int>();

    inum_cpu_ptr[0] = nlocal;
    nghost_cpu_ptr[0] = nghost;
    for (int ii=0; ii<nlocal; ii++) {
        int center_idx = ilist[ii];
        ilist_cpu[ii] = ilist[ii];
        numneigh_cpu[center_idx] = numneigh[center_idx];

        for (int jj=0; jj<numneigh[center_idx]; jj++) {
            int neigh_idx = firstneigh[center_idx][jj] & NEIGHMASK;
            firstneigh_cpu[center_idx*umax_num_neigh_atoms + jj] = neigh_idx;

            rcs_cpu[center_idx*umax_num_neigh_atoms*3 + jj*3 + 0] = x[neigh_idx][0] - x[center_idx][0];
            rcs_cpu[center_idx*umax_num_neigh_atoms*3 + jj*3 + 1] = x[neigh_idx][1] - x[center_idx][1];
            rcs_cpu[center_idx*umax_num_neigh_atoms*3 + jj*3 + 2] = x[neigh_idx][2] - x[center_idx][2];
        }
    }

    for (int ii=0; ii<nall; ii++)
        types_cpu[ii] = lmp2model_index[types[ii]];

    // 3. Copy to target device (CPU or GPU)
    this->binum_tensor.copy_(this->binum_tensor_cpu);
    this->bilist_tensor.copy_(this->bilist_tensor_cpu);
    this->bnumneigh_tensor.copy_(this->bnumneigh_tensor_cpu);
    this->bfirstneigh_tensor.copy_(this->bfirstneigh_tensor_cpu);
    this->brcs_tensor.copy_(this->brcs_tensor_cpu);
    this->btypes_tensor.copy_(this->btypes_tensor_cpu);
    this->bnghost_tensor.copy_(this->bnghost_tensor_cpu);
}


torch::autograd::variable_list AI2PotNodeCalculator::get_mlff_input()
{
    return {
        this->binum_tensor,
        this->bilist_tensor,
        this->bnumneigh_tensor,
        this->bfirstneigh_tensor,
        this->brcs_tensor,
        this->btypes_tensor,
        this->bnghost_tensor};
}


void AI2PotNodeCalculator::calculate_for_clmp(
    double &eng_vdwl,
    double **f,
    double *virial,
    int nlocal,
    int nghost,
    int eflag_global,
    int vflag_global)
{
    // Step 1.
    int nall = nlocal + nghost;
    torch::NoGradGuard no_grad;
    torch::autograd::variable_list output;

    if (vflag_global) {
        output = this->predict_efv(
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor,
            btypes_tensor,
            bnghost_tensor);
    } else {
        output = this->predict_ef(
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor,
            btypes_tensor,
            bnghost_tensor);
    }

    // Step 2. Assign lmp variable
    at::Tensor betot_tensor = output[0].to(c10::kCPU, this->torch_float_dtype);
    at::Tensor bforce_tensor = output[1].to(c10::kCPU, this->torch_float_dtype);
    at::Tensor bvirial_tensor;
    if (vflag_global)
        bvirial_tensor = output[2].to(c10::kCPU, this->torch_float_dtype);
    
    // Step 2.1. force
    float *bforce_ptr = bforce_tensor.data_ptr<float>();
    for (int ii=0; ii<nall; ii++)
        for (int aa=0; aa<3; aa++)
            f[ii][aa] += (double)bforce_ptr[ii*3 + aa];
    
    // Step 2.2. Energy
    if (eflag_global)
        eng_vdwl += (double)betot_tensor[0].item<float>();
    
    // Step 2.3. Virial
    if (vflag_global) {
        float *bvirial_ptr = bvirial_tensor.data_ptr<float>();
        virial[0] += (double)bvirial_ptr[0];
        virial[1] += (double)bvirial_ptr[4];
        virial[2] += (double)bvirial_ptr[8];
        virial[3] += (double)bvirial_ptr[1];
        virial[4] += (double)bvirial_ptr[2];
        virial[5] += (double)bvirial_ptr[5];
    }
}


void AI2PotNodeCalculator::calculate_local_gamma_for_clmp(double& local_gamma)
{
    at::Tensor gamma_structure_tensor = this->predict_gamma_local(
        this->binum_tensor,
        this->bilist_tensor,
        this->bnumneigh_tensor,
        this->bfirstneigh_tensor,
        this->brcs_tensor,
        this->btypes_tensor,
        bnghost_tensor)[0];

    local_gamma = gamma_structure_tensor[0].item<double>();
}


void AI2PotNodeCalculator::calculate_global_gamma_for_clmp(double& global_gamma)
{
    at::Tensor gamma_structure_tensor = this->predict_gamma_global(
        this->binum_tensor,
        this->bilist_tensor,
        this->bnumneigh_tensor,
        this->bfirstneigh_tensor,
        this->brcs_tensor,
        this->btypes_tensor,
        bnghost_tensor)[0];

    global_gamma = gamma_structure_tensor[0].item<double>();
}
