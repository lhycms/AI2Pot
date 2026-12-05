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
