/*
    Copyright 2025 Hanyu Liu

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

#include <mpi.h>
#include <chrono>

#include <iostream>
#include <stdio.h>
#include <cmath>
#include <string.h>
#include <cstring>

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "domain.h"

#include "pair_ai2pot.h"

using namespace LAMMPS_NS;


static std::string normalize_element_symbol(const std::string& symbol)
{
    if (symbol.empty()) return symbol;

    std::string result = symbol;
    result[0] = static_cast<char>(std::toupper(result[0]));

    for (size_t i = 1; i < result.size(); i++) {
        result[i] = static_cast<char>(std::tolower(result[i]));
    }

    return result;
}


static int element_to_atomic_number(const std::string& symbol)
{
    static const std::unordered_map<std::string, int> table = {
        {"H", 1}, {"He", 2},
        {"Li", 3}, {"Be", 4}, {"B", 5}, {"C", 6}, {"N", 7}, {"O", 8}, {"F", 9}, {"Ne", 10},
        {"Na", 11}, {"Mg", 12}, {"Al", 13}, {"Si", 14}, {"P", 15}, {"S", 16}, {"Cl", 17}, {"Ar", 18},
        {"K", 19}, {"Ca", 20}, {"Sc", 21}, {"Ti", 22}, {"V", 23}, {"Cr", 24}, {"Mn", 25}, {"Fe", 26},
        {"Co", 27}, {"Ni", 28}, {"Cu", 29}, {"Zn", 30}, {"Ga", 31}, {"Ge", 32}, {"As", 33}, {"Se", 34},
        {"Br", 35}, {"Kr", 36}, {"Rb", 37}, {"Sr", 38}, {"Y", 39}, {"Zr", 40}, {"Nb", 41}, {"Mo", 42},
        {"Tc", 43}, {"Ru", 44}, {"Rh", 45}, {"Pd", 46}, {"Ag", 47}, {"Cd", 48}, {"In", 49}, {"Sn", 50},
        {"Sb", 51}, {"Te", 52}, {"I", 53}, {"Xe", 54}, {"Cs", 55}, {"Ba", 56}, {"La", 57}, {"Ce", 58},
        {"Pr", 59}, {"Nd", 60}, {"Pm", 61}, {"Sm", 62}, {"Eu", 63}, {"Gd", 64}, {"Tb", 65}, {"Dy", 66},
        {"Ho", 67}, {"Er", 68}, {"Tm", 69}, {"Yb", 70}, {"Lu", 71}, {"Hf", 72}, {"Ta", 73}, {"W", 74},
        {"Re", 75}, {"Os", 76}, {"Ir", 77}, {"Pt", 78}, {"Au", 79}, {"Hg", 80}, {"Tl", 81}, {"Pb", 82},
        {"Bi", 83}, {"Po", 84}, {"At", 85}, {"Rn", 86}, {"Fr", 87}, {"Ra", 88}, {"Ac", 89}, {"Th", 90},
        {"Pa", 91}, {"U", 92}, {"Np", 93}, {"Pu", 94}, {"Am", 95}, {"Cm", 96}, {"Bk", 97}, {"Cf", 98},
        {"Es", 99}, {"Fm", 100}, {"Md", 101}, {"No", 102}, {"Lr", 103}, {"Rf", 104}, {"Db", 105},
        {"Sg", 106}, {"Bh", 107}, {"Hs", 108}, {"Mt", 109}, {"Ds", 110}, {"Rg", 111}, {"Cn", 112},
        {"Nh", 113}, {"Fl", 114}, {"Mc", 115}, {"Lv", 116}, {"Ts", 117}, {"Og", 118}
    };

    std::string key = normalize_element_symbol(symbol);

    auto iter = table.find(key);
    if (iter == table.end()) {
        return -1;
    }

    return iter->second;
}


void PairAI2Pot::construct_lmp2model_index()
{
    this->lmp2model_index.resize(atom->ntypes+1, -1);

    for (int lmp_index=1; lmp_index<atom->ntypes+1; lmp_index++) {
        int atomic_number = this->lmp_type_map[lmp_index];
        int lmp2model_val = -1;

        for (int model_index=0; model_index<static_cast<int>(this->model_type_map.size()); model_index++) {
            if (this->model_type_map[model_index] == atomic_number) {
                lmp2model_val = model_index;
                break;
            }
        }

        if (lmp2model_val == -1) {
            error->all(FLERR, "LAMMPS atom type is not included in AI2Pot model type_map");
        }

        this->lmp2model_index[lmp_index] = lmp2model_val;
    }
}


int PairAI2Pot::get_node_rank()
{
    MPI_Comm comm = world;
    MPI_Status comm_status;
    int comm_size;
    int comm_rank;
    char processor_name[MPI_MAX_PROCESSOR_NAME];
    int processor_name_len;
    MPI_Comm_size(comm, &comm_size);
    MPI_Comm_rank(comm, &comm_rank);
    MPI_Get_processor_name(processor_name, &processor_name_len);

    MPI_Comm node_comm;
    int node_rank;
    MPI_Comm_split_type(
        comm,
        MPI_COMM_TYPE_SHARED,
        comm_rank,
        MPI_INFO_NULL,
        &node_comm);
    MPI_Comm_rank(node_comm, &node_rank);

    MPI_Comm_free(&node_comm);

    return node_rank;
}


PairAI2Pot::PairAI2Pot(LAMMPS* lmp) : Pair(lmp)
{
    writedata = 0;
    no_virial_fdotr_compute = 1;
}


PairAI2Pot::~PairAI2Pot()
{
    if (allocated) {
        memory->destroy(setflag);
        memory->destroy(cutsq);
    }
    
    delete this->ai2pot_clmp_calculator_ptr;
}


void PairAI2Pot::allocate()
{
    allocated = 1;
    
    memory->create(setflag, atom->ntypes+1, atom->ntypes+1, "pair:setflag");
    for (int ii=1; ii<atom->ntypes+1; ii++)
        for (int jj=1; jj<atom->ntypes+1; jj++)
            setflag[ii][jj] = 0;
    memory->create(cutsq, atom->ntypes+1, atom->ntypes+1, "pair:cutsq");
}


void PairAI2Pot::settings(int argc, char **argv) {
    if ((argc != 1) && (argc != 4))
        error->all(FLERR, "Illegal pair_style command");

    std::string pt_path = argv[0];
    try {
        if (argc == 1) {
            this->ai2pot_clmp_calculator_ptr = new AI2PotClmpCalculator(
                pt_path,
                this->get_node_rank());
        } else if (argc == 4) { // Active learning
            std::string maxvol_matrix_inv_path = argv[1];
            this->al_flag = true;
            this->al_mode = argv[2];
            this->gamma_stop_threshold = std::stod(argv[3]);
            this->ai2pot_clmp_calculator_ptr = new AI2PotClmpCalculator(
                pt_path,
                this->get_node_rank(),
                maxvol_matrix_inv_path);
        } else {
            error->all(FLERR, "Please check the parameters for pair_style");
        }

        // 2. Log
        if (comm->me == 0) {
            std::string message;
            message += "AI2Pot: TorchScript model loaded successfully\n";
            message += "  model file      : " + pt_path + "\n";
            message += "  potential type  : " + this->ai2pot_clmp_calculator_ptr->get_potential_type() + "\n";
            message += "  device          : " + this->ai2pot_clmp_calculator_ptr->get_device_str() + "\n";
            message += "  torch dtype     : float32\n";
            utils::logmesg(lmp, message);
        }
    } catch (const std::exception &e) {
        utils::logmesg(
            lmp,
            std::string("AI2Pot: failed to load TorchScript model from %s\n")
            + std::string("PyTorch error message:\n%s\n")
            + pt_path
            + std::string(e.what()));
        error->all(FLERR, "Failed to load TorchScript model");
    }
}


void PairAI2Pot::coeff(int argc, char **argv) {
    if (!allocated)
        allocate();
    
    int ilo, ihi, jlo, jhi;
    utils::bounds(FLERR, argv[0], 1, atom->ntypes, ilo, ihi, error);
    utils::bounds(FLERR, argv[1], 1, atom->ntypes, jlo, jhi, error);

    // 1. cutoff
    cutoff = this->ai2pot_clmp_calculator_ptr->get_cutoff();

    // 2. setflag
    int count = 0;
    for (int i=ilo; i<=ihi; i++) {
        for (int j=std::max(jlo, i); j<=jhi; j++) {
            setflag[i][j] = 1;
            cutsq[i][j] = cutoff * cutoff;
            count++;
        }
    }
    if (count == 0)
        error->all(FLERR, "Incorrect args for pair coefficients");

    // 3. lmp2model_index
    const int* model_type_map_ptr = this->ai2pot_clmp_calculator_ptr->get_type_map();
    int ntypes_in_model = this->ai2pot_clmp_calculator_ptr->get_ntypes_in_model();
    this->model_type_map.clear();
    for (int i=0; i<ntypes_in_model; i++)
        this->model_type_map.push_back(model_type_map_ptr[i]);
    
    this->lmp_type_map.clear();
    this->lmp_type_map.resize(atom->ntypes+1, -1);
    for (int lmp_index=1; lmp_index<atom->ntypes+1; lmp_index++) {
        int atomic_numer = element_to_atomic_number(std::string(argv[lmp_index + 1]));
        this->lmp_type_map[lmp_index] = atomic_numer;
    }

    this->construct_lmp2model_index();

    // 4. Other attributions of model
    umax_num_neigh_atoms = this->ai2pot_clmp_calculator_ptr->get_umax_num_neigh_atoms();

    // 5. Log
    if (comm->me == 0) {
        std::string message;
        message += "AI2Pot: pair_coeff initialized\n";
        message += "  cutoff                 : " + std::to_string(cutoff) + "\n";
        message += "  umax_num_neigh_atoms   : " + std::to_string(umax_num_neigh_atoms) + "\n";

        message += "  model_type_map  : ";
        for (int z : model_type_map) {
            message += std::to_string(z) + " ";
        }
        message += "\n";

        message += "  lmp_type_map    : ";
        for (int i=1; i<atom->ntypes+1; i++) {
            message += std::to_string(lmp_type_map[i]) + " ";
        }
        message += "\n";

        message += "  lmp2model_map   : ";
        for (int i=1; i<atom->ntypes+1; i++) {
            message += std::to_string(lmp2model_index[i]) + " ";
        }
        message += "\n";

        utils::logmesg(lmp, message);
    }
}


double PairAI2Pot::init_one(int i, int j) {
    return cutoff;
}


void PairAI2Pot::init_style() {
    neighbor->add_request(this, NeighConst::REQ_FULL);
}


void PairAI2Pot::compute(int eflag, int vflag) {
    ev_init(eflag, vflag);
    if (eflag_atom)
        error->all(FLERR, "AI2Pot: per-atom energy is not supported yet");
    if (vflag_atom)
        error->all(FLERR, "AI2Pot: per-atom virial is not supported yet");
    bool fit_virial = this->ai2pot_clmp_calculator_ptr->fit_virial();
    if (vflag_global && !fit_virial)
        error->all(FLERR, "AI2Pot: LAMMPS requests virial, but this model does not output virial");

    // Step 1. Construct mlff_input
//auto start_cpu = std::chrono::high_resolution_clock::now(); // Time
    this->ai2pot_clmp_calculator_ptr->construct_mlff_input(
        atom->nlocal,
        list->ilist,
        list->numneigh,
        list->firstneigh,
        atom->x,
        atom->type,
        atom->nghost,
        this->lmp2model_index.data(),
        NEIGHMASK);
//auto end_cpu = std::chrono::high_resolution_clock::now();   // Time
    double **f = atom->f;
    int nlocal = atom->nlocal;
    int nall = atom->nlocal + atom->nghost;
    

    // Step 2. Forward && Assign lmp variable
//auto start_gpu = std::chrono::high_resolution_clock::now(); // Time
    this->ai2pot_clmp_calculator_ptr->find_for_clmp(
        eng_vdwl,
        f,
        virial,
        atom->nlocal,
        atom->nghost,
        eflag_global,
        vflag_global);
//auto end_gpu = std::chrono::high_resolution_clock::now(); // Time
// Time
//float cpu_time = std::chrono::duration<double, std::milli>(end_cpu - start_cpu).count();
//float gpu_time = std::chrono::duration<double, std::milli>(end_gpu - start_gpu).count();
//if (comm->me == 0) {
    //std::cout << "AI2Pot timing (ms):\n";
    //std::cout << "  CPU + neighbor + transfer: " << cpu_time << "\n";
    //std::cout << "  GPU forward: " << gpu_time << "\n";
//}
// Time

    // Step 2.1. Active learning
    if (this->al_flag) {
        double rank_gamma = 0.0;

        if (this->al_mode == "local") {
            this->ai2pot_clmp_calculator_ptr->find_local_gamma_for_clmp(rank_gamma);
        } else if (this->al_mode == "global") {
            this->ai2pot_clmp_calculator_ptr->find_global_gamma_for_clmp(rank_gamma);
        } else {
            error->all(FLERR, "Invalid al_mode: expected 'local' or 'global'.");
        }

        double global_gamma = 0.0;
        MPI_Allreduce(
            &rank_gamma,
            &global_gamma,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            world);
        if (global_gamma >= this->gamma_stop_threshold)
            error->all(FLERR, "AI2Pot: extrapolation grade exceeds stop threshold.");
    }
}
