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
#include <torch/script.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ai2pot_rt_lmp_api.h"
#include "ai2pot_rt_lmp_kernels.h"
#include "linearMtpRt_cuda.h"
#include "nnMtpRt_cuda.h"
#include "nepRt_cuda.h"


struct AI2PotRTEngine {
    torch::Device device{torch::kCPU};
    int device_index = 0;
    std::string potential_type;
    std::string device_str;
    std::string last_error;

    // Model parameters (device tensors).
    at::Tensor coeffs;
    at::Tensor linear_coeffs;
    at::Tensor w0;
    at::Tensor b0;
    at::Tensor w1;
    at::Tensor type_bias_norm;
    at::Tensor q_scaler;
    at::Tensor alpha_index_basic;
    at::Tensor alpha_index_times;
    at::Tensor alpha_moment_mapping;
    at::Tensor zbl_cks_norm;
    at::Tensor zbl_dks_norm;
    at::Tensor type_map_tensor;

    int chebyshev_size = 0;
    int alpha_moments_count = 0;
    int nmus = 0;
    int ntypes = 0;
    int num_neurons = 0;
    int n_radial_basis = 0;
    int n_angular_basis = 0;
    int l_max = 0;
    double rmax_angular = 0.0;
    double rmax_angular_norm = 0.0;
    int umax_num_neigh_atoms = 0;
    double scaling = 0.0;
    double rmax = 0.0;
    double rmin = 0.0;
    double zbl_rmax = 0.0;
    double zbl_typewise_factor = 0.0;
    double conv_energy = 1.0;
    double conv_length = 1.0;
    double inv_conv_energy = 1.0;
    double inv_conv_force = 1.0;
    double rmax_norm = 0.0;
    double rmin_norm = 0.0;
    double zbl_rmax_norm = 0.0;
    double zbl_typewise_factor_norm = 0.0;
    bool fit_virial = false;
    std::vector<int> type_map_host;

    // Keep the full Verlet list, including skin, across MD steps.
    at::Tensor candidate_counts;
    at::Tensor candidate_indices;
    // Compact model inputs refreshed from the candidates every step.
    at::Tensor binum;
    at::Tensor bilist;
    at::Tensor bnumneigh;
    at::Tensor bfirstneigh;
    at::Tensor brcs;
    at::Tensor btypes;
    at::Tensor bnghost;
    int packed_nlocal = -1;
    int packed_nall = -1;
    int packed_umax = -1;
    bool reduce_ghosts = false;

    // Device copy of the LAMMPS-type -> model-type map (ntypes+1 entries).
    int *d_lmp2model = nullptr;
    size_t d_lmp2model_capacity = 0;

    // Ghost local index -> owning local index (single-rank Kokkos mode).
    int *d_ghost_owner = nullptr;
    size_t d_ghost_owner_capacity = 0;

    // Host copies of the energy/virial scalars.
    float h_e_pin[1] = {0.0f};
    float h_v_pin[9] = {0.0f};
    bool timing = false;
    double time_enqueue = 0.0;
    double time_wait = 0.0;
    double time_rcs = 0.0;
    double time_op = 0.0;
    double time_forces = 0.0;
    double time_copy = 0.0;
    long long time_calls = 0;

    bool tensors_allocated = false;

    void set_error(const std::string &message) { last_error = message; }

    void init(const std::string &pt_path, int rank);
    ~AI2PotRTEngine();

    void allocate_tensors(int nlocal, int nall, int umax);
    void ensure_lmp2model_buffer(size_t entries);
    void ensure_ghost_owner_buffer(size_t entries);
    void report_timing();
};


namespace {

template <typename T>
void cuda_check(T status, const char *what, std::string &error)
{
    if (status != cudaSuccess) {
        error = std::string(what) + ": " + cudaGetErrorString(status);
        throw std::runtime_error(error);
    }
}

at::Tensor attr_tensor(torch::jit::script::Module &module,
                       const char *name,
                       const torch::Device &device)
{
    return module.attr(name).toTensor().to(device).contiguous();
}

int attr_int(torch::jit::script::Module &module, const char *name)
{
    return (int)module.attr(name).toInt();
}

double attr_double(torch::jit::script::Module &module, const char *name)
{
    return module.attr(name).toDouble();
}

bool attr_bool(torch::jit::script::Module &module, const char *name)
{
    return module.attr(name).toBool();
}

}   // namespace


void AI2PotRTEngine::init(const std::string &pt_path, int rank)
{
    if (!torch::cuda::is_available())
        throw std::runtime_error("ai2pot_rt requires CUDA, but torch::cuda::is_available() is false");

    timing = (getenv("AI2POT_RT_TIMING") != nullptr);
    if (rank >= 0) {
        device_index = rank;
        cuda_check(cudaSetDevice(device_index), "cudaSetDevice", last_error);
    } else {
        // Use the device already selected by the embedding framework (Kokkos),
        // which maps MPI ranks to GPUs consistently across nodes.
        cuda_check(cudaGetDevice(&device_index), "cudaGetDevice", last_error);
    }
    device = torch::Device(torch::kCUDA, device_index);
    device_str = device.str();

    torch::jit::script::Module module = torch::jit::load(pt_path);

    const bool has_mtp_level = module.hasattr("mtp_level");
    const bool has_num_neurons = module.hasattr("num_neurons");
    const bool has_rmax_radial = module.hasattr("rmax_radial");

    if (has_mtp_level && has_num_neurons)
        potential_type = "AI2POT-NNMTP";
    else if (has_mtp_level)
        potential_type = "AI2POT-MTP";
    else if (has_rmax_radial)
        potential_type = "AI2POT-NEP";
    else
        potential_type = "AI2Pot-custom";

    if (potential_type != "AI2POT-MTP" && potential_type != "AI2POT-NNMTP"
        && potential_type != "AI2POT-NEP") {
        throw std::runtime_error(
            "ai2pot_rt only supports AI2POT-MTP, AI2POT-NNMTP and AI2POT-NEP "
            "models, got: " + potential_type);
    }

    chebyshev_size = attr_int(module, "chebyshev_size");
    umax_num_neigh_atoms = attr_int(module, "umax_num_neigh_atoms");
    if (potential_type == "AI2POT-NEP") {
        rmax = attr_double(module, "rmax_radial");
        rmin = 0.0;
    } else {
        rmax = attr_double(module, "rmax");
        rmin = attr_double(module, "rmin");
    }
    zbl_rmax = attr_double(module, "zbl_rmax");
    zbl_typewise_factor = attr_double(module, "zbl_typewise_factor");
    fit_virial = attr_bool(module, "fit_virial");

    at::Tensor type_map_cpu = module.attr("type_map_tensor").toTensor().to(torch::kCPU);
    ntypes = (int)type_map_cpu.numel();
    type_map_host.resize(ntypes);
    const int *type_map_ptr = type_map_cpu.data_ptr<int>();
    for (int ii=0; ii<ntypes; ii++)
        type_map_host[ii] = type_map_ptr[ii];

    coeffs = attr_tensor(module, "coeffs_tensor", device);
    q_scaler = attr_tensor(module, "q_scaler_tensor", device);
    type_map_tensor = attr_tensor(module, "type_map_tensor", device);

    if (potential_type == "AI2POT-NEP") {
        n_radial_basis = attr_int(module, "n_radial_basis");
        n_angular_basis = attr_int(module, "n_angular_basis");
        l_max = attr_int(module, "l_max");
        num_neurons = attr_int(module, "num_neurons");
        rmax_angular = attr_double(module, "rmax_angular");
        w0 = attr_tensor(module, "w0_tensor", device);
        b0 = attr_tensor(module, "b0_tensor", device);
        w1 = attr_tensor(module, "w1_tensor", device);
        scaling = 1.0;
    } else {
        alpha_moments_count = attr_int(module, "alpha_moments_count");
        nmus = attr_int(module, "nmus");
        alpha_index_basic = attr_tensor(module, "alpha_index_basic_tensor", device);
        alpha_index_times = attr_tensor(module, "alpha_index_times_tensor", device);
        alpha_moment_mapping = attr_tensor(module, "alpha_moment_mapping_tensor", device);

        if (potential_type == "AI2POT-NNMTP") {
            num_neurons = attr_int(module, "num_neurons");
            w0 = attr_tensor(module, "w0_tensor", device);
            b0 = attr_tensor(module, "b0_tensor", device);
            w1 = attr_tensor(module, "w1_tensor", device);
            scaling = 1.0;
        } else {
            linear_coeffs = attr_tensor(module, "linear_coeffs_tensor", device);
            scaling = attr_double(module, "scaling");
        }
    }

    if (coeffs.scalar_type() != at::kFloat)
        throw std::runtime_error("ai2pot_rt requires a float32 model");

    at::Tensor type_bias = attr_tensor(module, "type_bias_tensor", device);
    at::Tensor zbl_cks = attr_tensor(module, "zbl_cks_tensor", device);
    at::Tensor zbl_dks = attr_tensor(module, "zbl_dks_tensor", device);

    conv_energy = (double)module.attr("conv_energy_tensor").toTensor().item<float>();
    conv_length = (double)module.attr("conv_length_tensor").toTensor().item<float>();
    inv_conv_energy = 1.0 / conv_energy;
    inv_conv_force = conv_length / conv_energy;

    rmax_norm = rmax * conv_length;
    rmin_norm = rmin * conv_length;
    rmax_angular_norm = rmax_angular * conv_length;
    zbl_rmax_norm = zbl_rmax * conv_length;
    if (getenv("AI2POT_RT_NO_ZBL") != nullptr)
        zbl_rmax_norm = 0.0;
    zbl_typewise_factor_norm = zbl_typewise_factor * conv_length;

    type_bias_norm = (type_bias * (float)conv_energy).contiguous();
    zbl_cks_norm = (zbl_cks * (float)(conv_length * conv_energy)).contiguous();
    zbl_dks_norm = (zbl_dks / (float)conv_length).contiguous();

    last_error.clear();
}


AI2PotRTEngine::~AI2PotRTEngine()
{
    if (d_lmp2model) {
        cudaFree(d_lmp2model);
        d_lmp2model = nullptr;
        d_lmp2model_capacity = 0;
    }
    if (d_ghost_owner) {
        cudaFree(d_ghost_owner);
        d_ghost_owner = nullptr;
        d_ghost_owner_capacity = 0;
    }
    report_timing();
}


void AI2PotRTEngine::allocate_tensors(int nlocal, int nall, int umax)
{
    auto int_options = torch::TensorOptions().dtype(torch::kInt32).device(device);
    auto float_options = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    binum = torch::zeros({1}, int_options);
    bilist = torch::zeros({1, nlocal}, int_options);
    candidate_counts = torch::empty({1, nlocal}, int_options);
    candidate_indices = torch::empty({1, nlocal, umax}, int_options);
    bnumneigh = torch::zeros({1, nlocal}, int_options);
    bfirstneigh = torch::zeros({1, nlocal, umax}, int_options);
    brcs = torch::zeros({1, nlocal, umax, 3}, float_options);
    btypes = torch::zeros({1, nall}, int_options);
    bnghost = torch::zeros({1}, int_options);

    tensors_allocated = true;
    packed_nlocal = nlocal;
    packed_nall = nall;
    packed_umax = umax;
}


void AI2PotRTEngine::ensure_lmp2model_buffer(size_t entries)
{
    size_t required = entries * sizeof(int);
    if (required <= d_lmp2model_capacity)
        return;
    if (d_lmp2model) {
        cudaFree(d_lmp2model);
        d_lmp2model = nullptr;
        d_lmp2model_capacity = 0;
    }
    cuda_check(cudaMalloc((void **)&d_lmp2model, required),
               "cudaMalloc(lmp2model map)", last_error);
    d_lmp2model_capacity = required;
}


void AI2PotRTEngine::ensure_ghost_owner_buffer(size_t entries)
{
    size_t required = entries * sizeof(int);
    if (required <= d_ghost_owner_capacity)
        return;
    if (d_ghost_owner) {
        cudaFree(d_ghost_owner);
        d_ghost_owner = nullptr;
        d_ghost_owner_capacity = 0;
    }
    cuda_check(cudaMalloc((void **)&d_ghost_owner, required),
               "cudaMalloc(ghost owner map)", last_error);
    d_ghost_owner_capacity = required;
}


void AI2PotRTEngine::report_timing()
{
    if (!timing || time_calls == 0)
        return;
    fprintf(stderr,
            "[AI2Pot-RT timing] calls=%lld  enqueue=%.3f ms (rcs=%.3f op=%.3f "
            "forces=%.3f copy=%.3f)  wait=%.3f ms  total=%.3f ms\n",
            time_calls,
            1e3 * time_enqueue / time_calls,
            1e3 * time_rcs / time_calls,
            1e3 * time_op / time_calls,
            1e3 * time_forces / time_calls,
            1e3 * time_copy / time_calls,
            1e3 * time_wait / time_calls,
            1e3 * (time_enqueue + time_wait) / time_calls);
}


static int engine_fail(AI2PotRTEngine *engine, const std::string &message)
{
    if (engine)
        engine->set_error(message);
    return -1;
}


static void dump_packed_neighbors(AI2PotRTEngine *engine,
                                  int nlocal,
                                  int nall,
                                  int umax)
{
    const char *path = getenv("AI2POT_RT_DUMP");
    if (!path || !*path)
        return;

    auto num = engine->candidate_counts[0].to(torch::kCPU).contiguous();
    auto list = engine->bilist[0].to(torch::kCPU).contiguous();
    auto first = engine->candidate_indices[0].to(torch::kCPU).contiguous();
    auto types = engine->btypes[0].to(torch::kCPU).contiguous();

    FILE *fp = fopen(path, "w");
    if (!fp)
        return;
    fprintf(fp, "%d %d %d\n", nlocal, nall, umax);
    const int *pnum = num.data_ptr<int>();
    const int *plist = list.data_ptr<int>();
    const int *pfirst = first.data_ptr<int>();
    const int *ptypes = types.data_ptr<int>();
    for (int ii=0; ii<nlocal; ii++) {
        const int center = plist[ii];
        const int count = pnum[center];
        fprintf(fp, "%d %d", center, count);
        for (int jj=0; jj<count; jj++)
            fprintf(fp, " %d", pfirst[(size_t)center * umax + jj]);
        fprintf(fp, "\n");
    }
    fprintf(fp, "T");
    for (int ii=0; ii<nall; ii++)
        fprintf(fp, " %d", ptypes[ii]);
    fprintf(fp, "\n");
    fclose(fp);
}


extern "C" {

AI2PotRTEngine *ai2pot_rt_engine_create(const char *pt_path,
                                        int device_index,
                                        char *errbuf,
                                        int errlen)
{
    try {
        AI2PotRTEngine *engine = new AI2PotRTEngine();
        try {
            engine->init(pt_path ? pt_path : "", device_index);
        } catch (...) {
            delete engine;
            throw;
        }
        return engine;
    } catch (const std::exception &error) {
        if (errbuf && errlen > 0)
            snprintf(errbuf, (size_t)errlen, "%s", error.what());
        return nullptr;
    }
}


void ai2pot_rt_engine_destroy(AI2PotRTEngine *engine)
{
    delete engine;
}


const char *ai2pot_rt_engine_potential_type(const AI2PotRTEngine *engine)
{
    return engine ? engine->potential_type.c_str() : "";
}


const char *ai2pot_rt_engine_device_str(const AI2PotRTEngine *engine)
{
    return engine ? engine->device_str.c_str() : "";
}


const char *ai2pot_rt_engine_last_error(const AI2PotRTEngine *engine)
{
    return engine ? engine->last_error.c_str() : "";
}


const int *ai2pot_rt_engine_type_map(const AI2PotRTEngine *engine)
{
    return (engine && !engine->type_map_host.empty()) ? engine->type_map_host.data() : nullptr;
}


int ai2pot_rt_engine_ntypes(const AI2PotRTEngine *engine)
{
    return engine ? engine->ntypes : 0;
}


int ai2pot_rt_engine_umax_num_neigh_atoms(const AI2PotRTEngine *engine)
{
    return engine ? engine->umax_num_neigh_atoms : 0;
}


double ai2pot_rt_engine_cutoff(const AI2PotRTEngine *engine)
{
    return engine ? engine->rmax : 0.0;
}


int ai2pot_rt_engine_fit_virial(const AI2PotRTEngine *engine)
{
    return engine ? (engine->fit_virial ? 1 : 0) : 0;
}


int ai2pot_rt_engine_pack_neighbors_device(AI2PotRTEngine *engine,
                                           int nlocal,
                                           int nghost,
                                           const int *d_ilist,
                                           const int *d_numneigh,
                                           const int *d_neighbors,
                                           int atom_stride,
                                           int neigh_stride,
                                           const double *d_x,
                                           const int *d_types,
                                           const int *d_tag,
                                           int lammps_ntypes,
                                           const int *lmp2model_index,
                                           int neighmask,
                                           int reduce_ghosts)
{
    if (!engine)
        return -1;
    try {
        if (nlocal < 0 || nghost < 0)
            return engine_fail(engine, "invalid nlocal/nghost");
        if (nlocal > 0 && (!d_ilist || !d_numneigh || !d_neighbors || !d_x
                           || !d_types || !d_tag))
            return engine_fail(engine, "null device neighbor/position/tag pointer");
        if (!lmp2model_index || lammps_ntypes <= 0)
            return engine_fail(engine, "invalid LAMMPS type map");

        const int nall = nlocal + nghost;
        cudaStream_t stream = 0;

        std::vector<int> numneigh_host((size_t)std::max(nlocal, 0));
        if (nlocal > 0) {
            cuda_check(cudaMemcpyAsync(numneigh_host.data(),
                                       d_numneigh,
                                       sizeof(int) * (size_t)nlocal,
                                       cudaMemcpyDeviceToHost, stream),
                       "copy numneigh", engine->last_error);
            cuda_check(cudaStreamSynchronize(stream),
                       "pack synchronize (numneigh)", engine->last_error);
        }

        int max_neigh = 0;
        for (int ii=0; ii<nlocal; ii++)
            max_neigh = std::max(max_neigh, numneigh_host[(size_t)ii]);

        int umax = ((max_neigh + 7) / 8) * 8;
        if (umax < 8)
            umax = 8;
        if (umax > engine->umax_num_neigh_atoms) {
            char message[256];
            snprintf(message, sizeof(message),
                     "LAMMPS neighbour count %d exceeds model capacity %d",
                     max_neigh, engine->umax_num_neigh_atoms);
            return engine_fail(engine, message);
        }

        if (!engine->tensors_allocated
            || engine->packed_nlocal != nlocal
            || engine->packed_nall != nall
            || engine->packed_umax != umax) {
            engine->allocate_tensors(nlocal, nall, umax);
        }

        engine->ensure_lmp2model_buffer((size_t)lammps_ntypes + 1);
        cuda_check(cudaMemcpyAsync(engine->d_lmp2model,
                                   lmp2model_index,
                                   sizeof(int) * ((size_t)lammps_ntypes + 1),
                                   cudaMemcpyHostToDevice, stream),
                   "copy lmp2model map", engine->last_error);

        const int binum_host = nlocal;
        const int bnghost_host = nghost;
        cuda_check(cudaMemcpyAsync(engine->binum.data_ptr<int>(),
                                   &binum_host,
                                   sizeof(int),
                                   cudaMemcpyHostToDevice, stream),
                   "copy binum", engine->last_error);
        cuda_check(cudaMemcpyAsync(engine->bnghost.data_ptr<int>(),
                                   &bnghost_host,
                                   sizeof(int),
                                   cudaMemcpyHostToDevice, stream),
                   "copy bnghost", engine->last_error);

        if (nlocal > 0) {
            ai2pot_rt_pack_candidates_launcher(engine->bilist.data_ptr<int>(),
                                               engine->candidate_counts.data_ptr<int>(),
                                               engine->candidate_indices.data_ptr<int>(),
                                               d_ilist,
                                               d_numneigh,
                                               d_neighbors,
                                               atom_stride,
                                               neigh_stride,
                                               d_x,
                                               nlocal,
                                               umax,
                                               neighmask,
                                               stream);
            cuda_check(cudaGetLastError(), "pack neighbors kernel", engine->last_error);
        }
        if (nall > 0) {
            ai2pot_rt_build_types_launcher(engine->btypes.data_ptr<int>(),
                                           d_types,
                                           engine->d_lmp2model,
                                           nall,
                                           stream);
            cuda_check(cudaGetLastError(), "build types kernel", engine->last_error);
        }

        engine->reduce_ghosts = (reduce_ghosts != 0);

        std::vector<int> h_tag((size_t)std::max(nall, 0));
        if (nall > 0 && engine->reduce_ghosts) {
            cuda_check(cudaMemcpyAsync(h_tag.data(),
                                       d_tag,
                                       sizeof(int) * (size_t)nall,
                                       cudaMemcpyDeviceToHost, stream),
                       "copy tags", engine->last_error);
        }
        cuda_check(cudaStreamSynchronize(stream), "pack device synchronize", engine->last_error);

        if (nall > 0 && engine->reduce_ghosts) {
            std::unordered_map<int, int> tag2local;
            tag2local.reserve((size_t)nlocal * 2 + 16);
            for (int ii=0; ii<nlocal; ii++)
                tag2local[h_tag[(size_t)ii]] = ii;

            std::vector<int> owner((size_t)nall, -1);
            int missing = 0;
            for (int g=nlocal; g<nall; g++) {
                auto iter = tag2local.find(h_tag[(size_t)g]);
                if (iter == tag2local.end()) {
                    missing++;
                } else {
                    owner[(size_t)g] = iter->second;
                }
            }
            if (missing > 0)
                return engine_fail(engine,
                                   "ghost owner map incomplete; device-side ghost "
                                   "reduction requires every ghost tag to match a "
                                   "local atom");

            engine->ensure_ghost_owner_buffer((size_t)nall);
            cuda_check(cudaMemcpyAsync(engine->d_ghost_owner,
                                       owner.data(),
                                       sizeof(int) * (size_t)nall,
                                       cudaMemcpyHostToDevice, stream),
                       "copy ghost owner map", engine->last_error);
            cuda_check(cudaStreamSynchronize(stream), "ghost owner synchronize",
                       engine->last_error);
        }

        dump_packed_neighbors(engine, nlocal, nall, umax);

        engine->last_error.clear();
        return 0;
    } catch (const std::exception &error) {
        return engine_fail(engine, error.what());
    }
}


int ai2pot_rt_engine_compute_device(AI2PotRTEngine *engine,
                                    const double *d_x,
                                    double *d_f,
                                    int nlocal,
                                    int nghost,
                                    int eflag_global,
                                    int vflag_global,
                                    double *energy_out,
                                    double *virial6_out,
                                    int reduce_ghosts)
{
    if (!engine)
        return -1;
    try {
        if (!engine->tensors_allocated)
            return engine_fail(engine, "neighbor data has not been packed");
        if (nlocal != engine->packed_nlocal || nlocal + nghost != engine->packed_nall)
            return engine_fail(engine, "nlocal/nghost changed without repacking");
        if (vflag_global && !engine->fit_virial)
            return engine_fail(engine, "LAMMPS requests virial but the model was not fitted with virial");

        if (energy_out)
            *energy_out = 0.0;
        if (virial6_out) {
            for (int ii=0; ii<6; ii++)
                virial6_out[ii] = 0.0;
        }

        const int nall = nlocal + nghost;
        if (nall <= 0)
            return 0;
        if (!d_x || !d_f)
            return engine_fail(engine, "null device position/force pointer");

        const int umax = engine->packed_umax;
        cudaStream_t stream = 0;
        c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getDefaultCUDAStream(engine->device_index));

        auto t0 = std::chrono::steady_clock::now();

        ai2pot_rt_compact_rcs_launcher(
            engine->brcs.data_ptr<float>(),
            engine->bnumneigh.data_ptr<int>(),
            engine->bfirstneigh.data_ptr<int>(),
            d_x,
            engine->bilist.data_ptr<int>(),
            engine->candidate_counts.data_ptr<int>(),
            engine->candidate_indices.data_ptr<int>(),
            nlocal, umax, (float)engine->conv_length,
            (float)std::max(engine->rmax_norm, engine->zbl_rmax_norm), stream);
        cuda_check(cudaGetLastError(), "build rcs kernel", engine->last_error);

        auto tq = std::chrono::steady_clock::now();

        std::vector<at::Tensor> output;
        if (engine->potential_type == "AI2POT-NEP") {
            if (vflag_global) {
                output = ai2pot::nep_rt::NepToEFVOpCUDA_RT(
                    engine->chebyshev_size,
                    engine->n_radial_basis,
                    engine->n_angular_basis,
                    engine->l_max,
                    engine->coeffs,
                    engine->w0,
                    engine->b0,
                    engine->w1,
                    engine->type_bias_norm,
                    engine->binum,
                    engine->bilist,
                    engine->bnumneigh,
                    engine->bfirstneigh,
                    engine->brcs,
                    engine->btypes,
                    engine->type_map_tensor,
                    nghost,
                    engine->rmax_norm,
                    engine->rmax_angular_norm,
                    engine->q_scaler,
                    engine->zbl_rmax_norm,
                    engine->zbl_typewise_factor_norm,
                    engine->zbl_cks_norm,
                    engine->zbl_dks_norm);
            } else {
                output = ai2pot::nep_rt::NepToEFOpCUDA_RT(
                    engine->chebyshev_size,
                    engine->n_radial_basis,
                    engine->n_angular_basis,
                    engine->l_max,
                    engine->coeffs,
                    engine->w0,
                    engine->b0,
                    engine->w1,
                    engine->type_bias_norm,
                    engine->binum,
                    engine->bilist,
                    engine->bnumneigh,
                    engine->bfirstneigh,
                    engine->brcs,
                    engine->btypes,
                    engine->type_map_tensor,
                    nghost,
                    engine->rmax_norm,
                    engine->rmax_angular_norm,
                    engine->q_scaler,
                    engine->zbl_rmax_norm,
                    engine->zbl_typewise_factor_norm,
                    engine->zbl_cks_norm,
                    engine->zbl_dks_norm);
            }
        } else if (engine->potential_type == "AI2POT-NNMTP") {
            if (vflag_global) {
                output = ai2pot::nnmtp_rt::NNMtpToEFVOpCUDA_RT(
                    engine->chebyshev_size,
                    engine->coeffs,
                    engine->w0,
                    engine->b0,
                    engine->w1,
                    engine->type_bias_norm,
                    engine->num_neurons,
                    engine->alpha_moments_count,
                    engine->alpha_index_basic,
                    engine->alpha_index_times,
                    engine->alpha_moment_mapping,
                    engine->nmus,
                    engine->binum,
                    engine->bilist,
                    engine->bnumneigh,
                    engine->bfirstneigh,
                    engine->brcs,
                    engine->btypes,
                    engine->type_map_tensor,
                    nghost,
                    engine->rmax_norm,
                    engine->rmin_norm,
                    engine->q_scaler,
                    engine->zbl_rmax_norm,
                    engine->zbl_typewise_factor_norm,
                    engine->zbl_cks_norm,
                    engine->zbl_dks_norm);
            } else {
                output = ai2pot::nnmtp_rt::NNMtpToEFOpCUDA_RT(
                    engine->chebyshev_size,
                    engine->coeffs,
                    engine->w0,
                    engine->b0,
                    engine->w1,
                    engine->type_bias_norm,
                    engine->num_neurons,
                    engine->alpha_moments_count,
                    engine->alpha_index_basic,
                    engine->alpha_index_times,
                    engine->alpha_moment_mapping,
                    engine->nmus,
                    engine->binum,
                    engine->bilist,
                    engine->bnumneigh,
                    engine->bfirstneigh,
                    engine->brcs,
                    engine->btypes,
                    engine->type_map_tensor,
                    nghost,
                    engine->rmax_norm,
                    engine->rmin_norm,
                    engine->q_scaler,
                    engine->zbl_rmax_norm,
                    engine->zbl_typewise_factor_norm,
                    engine->zbl_cks_norm,
                    engine->zbl_dks_norm);
            }
        } else if (vflag_global) {
            output = ai2pot::mtpr_rt::LinearMtpToEFVOpCUDA_RT(
                engine->chebyshev_size,
                engine->scaling,
                engine->coeffs,
                engine->linear_coeffs,
                engine->type_bias_norm,
                engine->alpha_moments_count,
                engine->alpha_index_basic,
                engine->alpha_index_times,
                engine->alpha_moment_mapping,
                engine->nmus,
                engine->binum,
                engine->bilist,
                engine->bnumneigh,
                engine->bfirstneigh,
                engine->brcs,
                engine->btypes,
                engine->type_map_tensor,
                nghost,
                engine->rmax_norm,
                engine->rmin_norm,
                engine->q_scaler,
                engine->zbl_rmax_norm,
                engine->zbl_typewise_factor_norm,
                engine->zbl_cks_norm,
                engine->zbl_dks_norm);
        } else {
            output = ai2pot::mtpr_rt::LinearMtpToEFOpCUDA_RT(
                engine->chebyshev_size,
                engine->scaling,
                engine->coeffs,
                engine->linear_coeffs,
                engine->type_bias_norm,
                engine->alpha_moments_count,
                engine->alpha_index_basic,
                engine->alpha_index_times,
                engine->alpha_moment_mapping,
                engine->nmus,
                engine->binum,
                engine->bilist,
                engine->bnumneigh,
                engine->bfirstneigh,
                engine->brcs,
                engine->btypes,
                engine->type_map_tensor,
                nghost,
                engine->rmax_norm,
                engine->rmin_norm,
                engine->q_scaler,
                engine->zbl_rmax_norm,
                engine->zbl_typewise_factor_norm,
                engine->zbl_cks_norm,
                engine->zbl_dks_norm);
        }

        auto top = std::chrono::steady_clock::now();

        ai2pot_rt_zero_ghost_force_launcher(d_f, nlocal, nall, stream);
        cuda_check(cudaGetLastError(), "zero ghost force kernel", engine->last_error);

        ai2pot_rt_add_force_launcher(d_f,
                                     output[1].data_ptr<float>(),
                                     (long long)nall * 3,
                                     engine->inv_conv_force,
                                     stream);
        cuda_check(cudaGetLastError(), "add force kernel", engine->last_error);

        if (reduce_ghosts != 0 && engine->d_ghost_owner) {
            ai2pot_rt_reduce_ghost_force_launcher(d_f,
                                                  engine->d_ghost_owner,
                                                  nlocal,
                                                  nall,
                                                  stream);
            cuda_check(cudaGetLastError(), "reduce ghost force kernel", engine->last_error);
        }

        auto tf = std::chrono::steady_clock::now();

        if (eflag_global) {
            cuda_check(cudaMemcpyAsync(engine->h_e_pin,
                                       output[0].data_ptr<float>(),
                                       sizeof(float),
                                       cudaMemcpyDeviceToHost, stream),
                       "copy energy", engine->last_error);
        }
        if (vflag_global) {
            cuda_check(cudaMemcpyAsync(engine->h_v_pin,
                                       output[2].data_ptr<float>(),
                                       sizeof(float) * 9,
                                       cudaMemcpyDeviceToHost, stream),
                       "copy virial", engine->last_error);
        }

        auto t1 = std::chrono::steady_clock::now();
        cuda_check(cudaStreamSynchronize(stream), "compute device synchronize", engine->last_error);
        auto t2 = std::chrono::steady_clock::now();

        if (eflag_global && energy_out)
            *energy_out = (double)engine->h_e_pin[0] * engine->inv_conv_energy;

        if (vflag_global && virial6_out) {
            const double scale = engine->inv_conv_energy;
            virial6_out[0] = (double)engine->h_v_pin[0] * scale;
            virial6_out[1] = (double)engine->h_v_pin[4] * scale;
            virial6_out[2] = (double)engine->h_v_pin[8] * scale;
            virial6_out[3] = (double)engine->h_v_pin[1] * scale;
            virial6_out[4] = (double)engine->h_v_pin[2] * scale;
            virial6_out[5] = (double)engine->h_v_pin[5] * scale;
        }

        if (engine->timing) {
            engine->time_enqueue += std::chrono::duration<double>(t1 - t0).count();
            engine->time_wait += std::chrono::duration<double>(t2 - t1).count();
            engine->time_rcs += std::chrono::duration<double>(tq - t0).count();
            engine->time_op += std::chrono::duration<double>(top - tq).count();
            engine->time_forces += std::chrono::duration<double>(tf - top).count();
            engine->time_copy += std::chrono::duration<double>(t1 - tf).count();
            engine->time_calls++;
            if ((engine->time_calls % 10) == 0)
                engine->report_timing();
        }

        engine->last_error.clear();
        return 0;
    } catch (const std::exception &error) {
        return engine_fail(engine, error.what());
    }
}

}   // extern "C"
