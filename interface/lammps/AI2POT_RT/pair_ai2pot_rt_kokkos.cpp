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

#include <mpi.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "pair_ai2pot_rt_kokkos.h"

#include "atom.h"
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "kokkos.h"
#include "memory.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include "ai2pot_rt_lmp_api.h"


using namespace LAMMPS_NS;


static std::string ai2pot_rt_normalize_symbol(const std::string &symbol)
{
    if (symbol.empty())
        return symbol;

    std::string result = symbol;
    result[0] = static_cast<char>(std::toupper(result[0]));

    for (size_t i=1; i<result.size(); i++)
        result[i] = static_cast<char>(std::tolower(result[i]));

    return result;
}


static int ai2pot_rt_atomic_number(const std::string &symbol)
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
        {"Nh", 113}, {"Fl", 114}, {"Mc", 115}, {"Lv", 116}, {"Ts", 117}, {"Og", 118}};

    std::string key = ai2pot_rt_normalize_symbol(symbol);

    auto iter = table.find(key);
    if (iter == table.end())
        return -1;

    return iter->second;
}


template<class DeviceType>
PairAI2PotRTKokkos<DeviceType>::PairAI2PotRTKokkos(LAMMPS *lmpptr)
    : Pair(lmpptr)
{
    writedata = 0;
    // The model returns its analytic virial; do not let LAMMPS replace it
    // with the (pairwise-only) F.R virial.
    no_virial_fdotr_compute = 1;

    execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
    // Kokkos runs with newton off; the engine reduces neighbour cross terms
    // from ghost images into their local owners on the device for the
    // single-rank case, and LAMMPS' reverse communication is used otherwise.
    datamask_read = X_MASK | TYPE_MASK | TAG_MASK | F_MASK;
    datamask_modify = F_MASK;
    comm_reverse = 3;
    comm_reverse_off = 3;
}


template<class DeviceType>
PairAI2PotRTKokkos<DeviceType>::~PairAI2PotRTKokkos()
{
    if (allocated) {
        memory->destroy(setflag);
        memory->destroy(cutsq);
    }

    if (engine) {
        ai2pot_rt_engine_destroy(engine);
        engine = nullptr;
    }
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::allocate()
{
    allocated = 1;

    memory->create(setflag, atom->ntypes + 1, atom->ntypes + 1, "pair:setflag");
    for (int ii=1; ii<atom->ntypes+1; ii++)
        for (int jj=1; jj<atom->ntypes+1; jj++)
            setflag[ii][jj] = 0;
    memory->create(cutsq, atom->ntypes + 1, atom->ntypes + 1, "pair:cutsq");
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::check_engine()
{
    if (!engine)
        error->all(FLERR, "AI2Pot-RT/KK: pair style has not been initialized");
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::settings(int argc, char **argv)
{
    if (argc != 1)
        error->all(FLERR, "Illegal pair_style command: expected "
                          "pair_style ai2pot_rt/kk <model.pt>");

    std::string pt_path = argv[0];

    if (engine) {
        ai2pot_rt_engine_destroy(engine);
        engine = nullptr;
    }

    char errbuf[1024];
    errbuf[0] = '\0';
    // -1: let the engine use the CUDA device already selected by Kokkos,
    // which implements the MPI-rank-to-GPU mapping across nodes.
    engine = ai2pot_rt_engine_create(pt_path.c_str(), -1, errbuf, sizeof(errbuf));
    if (!engine)
        error->all(FLERR, std::string("AI2Pot-RT/KK: failed to load model: ") + errbuf);

    std::string ptype = ai2pot_rt_engine_potential_type(engine);
    if (ptype != "AI2POT-MTP" && ptype != "AI2POT-NNMTP" && ptype != "AI2POT-NEP")
        error->all(FLERR, "AI2Pot-RT/KK supports only AI2POT-MTP, AI2POT-NNMTP "
                          "and AI2POT-NEP models");

    fit_virial = ai2pot_rt_engine_fit_virial(engine) != 0;
    umax_num_neigh_atoms = ai2pot_rt_engine_umax_num_neigh_atoms(engine);
    cutoff = ai2pot_rt_engine_cutoff(engine);

    if (comm->me == 0) {
        std::string message;
        message += "AI2Pot-RT/KK: TorchScript model loaded successfully\n";
        message += "  model file      : " + pt_path + "\n";
        message += "  potential type  : " + ptype + "\n";
        message += "  device          : "
                   + std::string(ai2pot_rt_engine_device_str(engine)) + "\n";
        message += "  cutoff          : " + std::to_string(cutoff) + "\n";
        message += "  umax_num_neigh  : " + std::to_string(umax_num_neigh_atoms) + "\n";
        utils::logmesg(lmp, message);
    }
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::construct_lmp2model_index()
{
    lmp2model_index.resize(atom->ntypes + 1, -1);

    for (int lmp_index=1; lmp_index<atom->ntypes+1; lmp_index++) {
        int atomic_number = lmp_type_map[lmp_index];
        int lmp2model_val = -1;

        for (int model_index=0; model_index<(int)model_type_map.size(); model_index++) {
            if (model_type_map[model_index] == atomic_number) {
                lmp2model_val = model_index;
                break;
            }
        }

        if (lmp2model_val == -1)
            error->all(FLERR, "LAMMPS atom type is not included in the AI2Pot model type_map");

        lmp2model_index[lmp_index] = lmp2model_val;
    }
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::coeff(int argc, char **argv)
{
    if (!allocated)
        allocate();

    int ilo, ihi, jlo, jhi;
    utils::bounds(FLERR, argv[0], 1, atom->ntypes, ilo, ihi, error);
    utils::bounds(FLERR, argv[1], 1, atom->ntypes, jlo, jhi, error);

    check_engine();
    cutoff = ai2pot_rt_engine_cutoff(engine);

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

    const int *model_type_map_ptr = ai2pot_rt_engine_type_map(engine);
    const int ntypes_in_model = ai2pot_rt_engine_ntypes(engine);
    model_type_map.clear();
    for (int i=0; i<ntypes_in_model; i++)
        model_type_map.push_back(model_type_map_ptr[i]);

    lmp_type_map.assign(atom->ntypes + 1, -1);
    for (int lmp_index=1; lmp_index<atom->ntypes+1; lmp_index++) {
        int atomic_number = ai2pot_rt_atomic_number(std::string(argv[lmp_index + 1]));
        if (atomic_number == -1)
            error->all(FLERR, "Unknown element symbol in pair coefficients");
        lmp_type_map[lmp_index] = atomic_number;
    }

    construct_lmp2model_index();

    umax_num_neigh_atoms = ai2pot_rt_engine_umax_num_neigh_atoms(engine);

    if (comm->me == 0) {
        std::string message;
        message += "AI2Pot-RT/KK: pair_coeff initialized\n";
        message += "  cutoff                 : " + std::to_string(cutoff) + "\n";
        message += "  umax_num_neigh_atoms   : " + std::to_string(umax_num_neigh_atoms) + "\n";

        message += "  model_type_map  : ";
        for (int z : model_type_map)
            message += std::to_string(z) + " ";
        message += "\n";

        message += "  lmp_type_map    : ";
        for (int i=1; i<atom->ntypes+1; i++)
            message += std::to_string(lmp_type_map[i]) + " ";
        message += "\n";

        message += "  lmp2model_map   : ";
        for (int i=1; i<atom->ntypes+1; i++)
            message += std::to_string(lmp2model_index[i]) + " ";
        message += "\n";

        utils::logmesg(lmp, message);
    }
}


template<class DeviceType>
double PairAI2PotRTKokkos<DeviceType>::init_one(int i, int j)
{
    return cutoff;
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::init_style()
{
    if (!lmp->kokkos)
        error->all(FLERR, "AI2Pot-RT/KK: Kokkos is not active; run with '-k on g 1'");
    if (lmp->kokkos->ngpus <= 0)
        error->all(FLERR, "AI2Pot-RT/KK requires the CUDA Kokkos backend with a GPU");

    neighflag = lmp->kokkos->neighflag;
    if (neighflag != FULL)
        error->all(FLERR, "AI2Pot-RT/KK requires full neighbor lists "
                          "(run with '-pk kokkos neigh full')");

    neighbor->add_request(this, NeighConst::REQ_FULL);
    auto request = neighbor->find_request(this);
    request->set_kokkos_device(std::is_same_v<DeviceType, LMPDeviceType>);
    request->set_kokkos_host(std::is_same_v<DeviceType, LMPHostType> &&
                             !std::is_same_v<DeviceType, LMPDeviceType>);
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::compute(int eflag_in, int vflag_in)
{
    eflag = eflag_in;
    vflag = vflag_in;

    if (neighflag == FULL)
        this->no_virial_fdotr_compute = 1;
    ev_init(eflag, vflag, 0);

    if (eflag_atom || vflag_atom)
        error->all(FLERR, "AI2Pot-RT/KK: per-atom energy/virial is not supported yet");
    check_engine();
    if (vflag_global && !fit_virial)
        error->all(FLERR, "AI2Pot-RT/KK: LAMMPS requests virial, "
                          "but this model does not output virial");
    if (!list)
        error->all(FLERR, "AI2Pot-RT/KK: no neighbor list");

    auto *atomKK = (AtomKokkos *)atom;
    // Single rank: the engine folds ghost forces into local owners on the
    // device. Multiple ranks: return ghost forces with LAMMPS' standard
    // reverse communication (KiB-sized host round trip per step).
    const bool device_ghost_reduce = (comm->nprocs == 1);
    const bool debug_force = (getenv("AI2POT_RT_DEBUG_FORCE") != nullptr);

    // Standard Kokkos sync protocol: bring the device views up to date on
    // entry (with auto_sync the host is the authoritative mirror) and publish
    // the freshly written device forces on exit. Without the exit publish the
    // host keeps the pre-compute (zeroed) forces and the next integration step
    // copies them back over the model forces.
    atomKK->sync(execution_space, datamask_read);

    // The engine works on the CUDA default stream; make sure pending Kokkos
    // work (force zeroing, neighbor build) is finished before it runs.
    Kokkos::fence();

    x = atomKK->k_x.view<DeviceType>();
    f = atomKK->k_f.view<DeviceType>();
    type = atomKK->k_type.view<DeviceType>();

    nlocal = atom->nlocal;
    const int nghost = atom->nghost;
    nall = nlocal + nghost;

    if (!list->kokkos || list->inum != nlocal)
        error->all(FLERR, "AI2Pot-RT/KK: expected a full Kokkos neighbor list "
                          "covering all local atoms");

    const bool repack = (neighbor->ago == 0) || (nlocal != packed_nlocal)
                        || (nall != packed_nall);
    if (repack) {
        auto *listKK = (NeighListKokkos<DeviceType> *)list;
        int status = ai2pot_rt_engine_pack_neighbors_device(
            engine,
            nlocal,
            nghost,
            listKK->d_ilist.data(),
            listKK->d_numneigh.data(),
            listKK->d_neighbors.data(),
            (int)listKK->d_neighbors.stride(0),
            (int)listKK->d_neighbors.stride(1),
            x.data(),
            type.data(),
            atomKK->k_tag.view<DeviceType>().data(),
            atom->ntypes,
            lmp2model_index.data(),
            NEIGHMASK,
            device_ghost_reduce ? 1 : 0);
        if (status != 0)
            error->all(FLERR,
                       std::string("AI2Pot-RT/KK: neighbour packing failed: ")
                       + ai2pot_rt_engine_last_error(engine));

        packed_nlocal = nlocal;
        packed_nall = nall;
    }

    double energy = 0.0;
    double virial6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int status = ai2pot_rt_engine_compute_device(engine,
                                                 x.data(),
                                                 f.data(),
                                                 nlocal,
                                                 nghost,
                                                 eflag_global,
                                                 vflag_global,
                                                 &energy,
                                                 virial6,
                                                 device_ghost_reduce ? 1 : 0);
    if (status != 0)
        error->all(FLERR,
                   std::string("AI2Pot-RT/KK: inference failed: ")
                   + ai2pot_rt_engine_last_error(engine));

    if (eflag_global)
        eng_vdwl += energy;
    if (vflag_global) {
        virial[0] += virial6[0];
        virial[1] += virial6[1];
        virial[2] += virial6[2];
        virial[3] += virial6[3];
        virial[4] += virial6[4];
        virial[5] += virial6[5];
    }

    if (!device_ghost_reduce) {
        // Multi-rank: publish the model forces (including ghost-image cross
        // terms) to the host, return them to their owners with LAMMPS'
        // reverse communication, and push the reduced forces back to the
        // device for the Kokkos integrator.
        atomKK->modified(execution_space, F_MASK);
        atomKK->sync(Host, F_MASK);
        double ghost[3] = {0.0, 0.0, 0.0};
        double before[3] = {0.0, 0.0, 0.0};
        if (debug_force) {
            for (int i=nlocal; i<nall; i++)
                for (int d=0; d<3; d++) ghost[d] += atom->f[i][d];
            for (int i=0; i<nlocal; i++)
                for (int d=0; d<3; d++) before[d] += atom->f[i][d];
        }
        comm->reverse_comm(this);
        if (debug_force) {
            double after[3] = {0.0, 0.0, 0.0};
            for (int i=0; i<nlocal; i++)
                for (int d=0; d<3; d++) after[d] += atom->f[i][d];
            fprintf(stderr,
                    "[AI2Pot-RT mr] step=%lld rank=%d nlocal=%d nall=%d "
                    "ghost=(%.6g %.6g %.6g) before=(%.6g %.6g %.6g) "
                    "after=(%.6g %.6g %.6g)\n",
                    update->ntimestep, comm->me, nlocal, nall,
                    ghost[0], ghost[1], ghost[2],
                    before[0], before[1], before[2],
                    after[0], after[1], after[2]);
        }
        atomKK->modified(Host, F_MASK);
        atomKK->sync(execution_space, F_MASK);
    }

    // Publish the final forces (device -> host under auto_sync) so that the
    // next Kokkos consumer sees them.
    atomKK->modified(execution_space, F_MASK);

    if (const char *force_path = getenv("AI2POT_RT_DUMP_FORCE")) {
        atomKK->sync(Host, F_MASK);
        std::string out_path = force_path;
        if (comm->nprocs > 1)
            out_path += "." + std::to_string(comm->me);
        if (getenv("AI2POT_RT_DUMP_FORCE_STEP") != nullptr)
            out_path += "." + std::to_string(update->ntimestep);
        if (FILE *fp = fopen(out_path.c_str(), "w")) {
            for (int i=0; i<nlocal; i++)
                fprintf(fp, "%d %d %.17g %.17g %.17g\n", i, atom->tag[i],
                        atom->f[i][0], atom->f[i][1], atom->f[i][2]);
            fclose(fp);
        }
    }
}


template<class DeviceType>
int PairAI2PotRTKokkos<DeviceType>::pack_reverse_comm(int n, int first, double *buf)
{
    int m = 0;
    const int last = first + n;
    for (int i=first; i<last; i++) {
        buf[m++] = atom->f[i][0];
        buf[m++] = atom->f[i][1];
        buf[m++] = atom->f[i][2];
    }
    return m;
}


template<class DeviceType>
void PairAI2PotRTKokkos<DeviceType>::unpack_reverse_comm(int n, int *list, double *buf)
{
    int m = 0;
    for (int i=0; i<n; i++) {
        const int j = list[i];
        atom->f[j][0] += buf[m++];
        atom->f[j][1] += buf[m++];
        atom->f[j][2] += buf[m++];
    }
}


namespace LAMMPS_NS {
template class PairAI2PotRTKokkos<LMPDeviceType>;
}
