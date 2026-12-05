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

#ifdef PAIR_CLASS
PairStyle(ai2pot, PairAI2Pot)
#else

#ifndef LMP_PAIR_AI2POT_H
#define LMP_PAIR_AI2POT_H

#include "pair.h"
#include <iostream>
#include <stdio.h>
#include <vector>
#include <unordered_map>
#include <cctype>

namespace LAMMPS_NS {


class PairAI2Pot : public Pair {
public:
    PairAI2Pot(class LAMMPS*);
    ~PairAI2Pot();

    int get_node_rank();
    std::vector<int> get_lmp2model_type_map(
        const std::vector<int>& model_type_map, 
        const std::vector<int>& lmp_type_map);
    void construct_mlff_input();

    void settings(int, char**) override;
    void coeff(int, char**) override;
    double init_one(int, int) override;
    void init_style() override;
    void compute(int eflag, int vflag) override;

protected:
    virtual void allocate();

private:
    std::vector<int> model_type_map;
    std::vector<int> lmp_type_map;
    std::vector<int> lmp2model_index;

    
};  // class : PairAI2Pot

};  // namespace : LAMMPS_NS

#endif

#endif