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

#ifndef AI2POT_CLMP_CALCULATOR
#define AI2POT_CLMP_CALCULATOR


// Forward declaration
class AI2PotNodeCalculator;


class AI2PotClmpCalculator {
public:
    AI2PotClmpCalculator() = default;

    AI2PotClmpCalculator(
        std::string pt_path,
        int node_rank);
    
    AI2PotClmpCalculator(
        std::string pt_path,
        int node_rank,
        std::string maxvol_matrix_inv_path);

    ~AI2PotClmpCalculator();
    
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
    
    void find_for_clmp(
        double &eng_vdwl,
        double **f,
        double *virial,
        int nlocal,
        int nghost,
        int eflag_global,
        int vflag_global);
    
    void find_local_gamma_for_clmp(double &local_gamma);

    void find_global_gamma_for_clmp(double &global_gamma);

    const std::string get_potential_type();

    const std::string get_device_str();

    const int* get_type_map();

    const int get_ntypes_in_model();

    const bool fit_virial();

    const int get_umax_num_neigh_atoms();

    const double get_cutoff();

    AI2PotNodeCalculator* ai2pot_node_calculator_ptr;
};   // class : Ai2PotClmpCalculator


#endif
