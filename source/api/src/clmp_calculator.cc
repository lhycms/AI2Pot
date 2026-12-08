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

#include <string>

#include "../include/node_calculator.h"
#include "../include/clmp_calculator.h"


AI2PotClmpCalculator::AI2PotClmpCalculator(
    std::string pt_path,
    int node_rank)
{
    this->ai2pot_node_calculator_ptr = new AI2PotNodeCalculator(
        pt_path,
        node_rank);
}


AI2PotClmpCalculator::AI2PotClmpCalculator(
    std::string pt_path,
    int node_rank,
    std::string maxvol_matrix_inv_path)
{
    this->ai2pot_node_calculator_ptr = new AI2PotNodeCalculator(
        pt_path,
        node_rank,
        maxvol_matrix_inv_path);

    if (this->get_potential_type() != "AI2POT-MTP") {
        throw std::runtime_error("D-optimality-based active learning is only supported for MTP.");
        std::exit(EXIT_FAILURE);
    }
}


AI2PotClmpCalculator::~AI2PotClmpCalculator() {
    delete this->ai2pot_node_calculator_ptr;
}


void AI2PotClmpCalculator::construct_mlff_input(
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
    this->ai2pot_node_calculator_ptr->construct_mlff_input(
        nlocal,
        ilist,
        numneigh,
        firstneigh,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);
}


void AI2PotClmpCalculator::find_for_clmp(
    double &eng_vdwl,
    double **f,
    double *virial,
    int nlocal,
    int nghost,
    int eflag_global,
    int vflag_global)
{
    this->ai2pot_node_calculator_ptr->calculate_for_clmp(
        eng_vdwl,
        f,
        virial,
        nlocal,
        nghost,
        eflag_global,
        vflag_global);
}


void AI2PotClmpCalculator::find_local_gamma_for_clmp(double &local_gamma)
{
    this->ai2pot_node_calculator_ptr->calculate_local_gamma_for_clmp(local_gamma);
}


void AI2PotClmpCalculator::find_global_gamma_for_clmp(double &global_gamma) {
    this->ai2pot_node_calculator_ptr->calculate_global_gamma_for_clmp(global_gamma);
}


const std::string AI2PotClmpCalculator::get_potential_type() {
    return this->ai2pot_node_calculator_ptr->get_potential_type();
}


const std::string AI2PotClmpCalculator::get_device_str() {
    return this->ai2pot_node_calculator_ptr->device.str();
}


const int *AI2PotClmpCalculator::get_type_map() {
    const int *type_map = this->ai2pot_node_calculator_ptr->get_type_map();

    return type_map;
}


const int AI2PotClmpCalculator::get_ntypes_in_model() {
    return this->ai2pot_node_calculator_ptr->model.attr("type_map_tensor").toTensor().size(0);
}


const bool AI2PotClmpCalculator::fit_virial() {
    return this->ai2pot_node_calculator_ptr->fit_virial();
}


const int AI2PotClmpCalculator::get_umax_num_neigh_atoms() {
    return this->ai2pot_node_calculator_ptr->get_umax_num_neigh_atoms();
}


const double AI2PotClmpCalculator::get_cutoff() {
    double cutoff;
    if (this->ai2pot_node_calculator_ptr->model.hasattr("mtp_level"))
        return (double)this->ai2pot_node_calculator_ptr->model.attr("rmax").toDouble();
    else
        return (double)this->ai2pot_node_calculator_ptr->model.attr("rmax_radial").toDouble();
}
