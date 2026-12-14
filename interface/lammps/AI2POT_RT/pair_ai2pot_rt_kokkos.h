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

#ifdef PAIR_CLASS
// clang-format off
PairStyle(ai2pot_rt/kk, PairAI2PotRTKokkos<LMPDeviceType>);
PairStyle(ai2pot_rt/kk/device, PairAI2PotRTKokkos<LMPDeviceType>);
// clang-format on
#else

#ifndef LMP_PAIR_AI2POT_RT_KOKKOS_H
#define LMP_PAIR_AI2POT_RT_KOKKOS_H

#include <string>
#include <vector>

#include "pair.h"
#include "neigh_list_kokkos.h"
#include "kokkos_type.h"

#include "ai2pot_rt_lmp_api.h"

namespace LAMMPS_NS {

template<class DeviceType>
class PairAI2PotRTKokkos : public Pair {
 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  PairAI2PotRTKokkos(class LAMMPS *);
  ~PairAI2PotRTKokkos() override;

  void settings(int, char **) override;
  void coeff(int, char **) override;
  double init_one(int, int) override;
  void init_style() override;
  void compute(int, int) override;
  virtual void allocate();

  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

 protected:
  void construct_lmp2model_index();
  void check_engine();

  AI2PotRTEngine *engine = nullptr;

  std::vector<int> model_type_map;
  std::vector<int> lmp_type_map;
  std::vector<int> lmp2model_index;

  double cutoff = 0.0;
  int umax_num_neigh_atoms = 0;
  bool fit_virial = false;

  int packed_nlocal = -1;
  int packed_nall = -1;

  // Use Pair::execution_space (set in the constructor); redeclaring it here
  // would shadow the base member that VerletKokkos inspects.
  typename AT::t_x_array_randomread x;
  typename AT::t_f_array f;
  typename AT::t_int_1d_randomread type;

  int neighflag = 0;
  int nlocal = 0;
  int nall = 0;
  int eflag = 0;
  int vflag = 0;
};

}   // namespace LAMMPS_NS

#endif
#endif
