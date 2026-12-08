#include <gtest/gtest.h>
#include <torch/torch.h>
#include <ATen/ATen.h>
#include <torch/script.h>
#include <stdio.h>
#include <iostream>
#include <string>

#include "../include/node_calculator.h"
#include "../../nblist/include/structure.h"
#include "../../nblist/include/neighborList.h"


typedef float real;
#define NEIGHMASK 0x1FFFFFFF


class AI2PotNodeCalculatorTest : public ::testing::Test {
protected:
    std::string pt_path;
    torch::Device device = torch::kCUDA;
    int node_rank;

    int num_atoms;
    real basis_vectors[3][3];
    int atomic_numbers[12];
    real frac_coords[12][3];
    real rcut;
    real bin_size_xyz[3];
    bool pbc_xyz[3];
    int type_map[2];

    int umax_num_neigh_atoms;
    int inum;
    int *ilist;
    int *numneigh;
    int *firstneigh;
    real *rcs;
    int *types;
    int nghost;
    int *lmp2model_index;
    int **firstneigh_2d;
    double **x;

    ai2pot::Structure<real> structure;
    ai2pot::NeighborList<real> neighbor_list;

    std::string maxvol_matrix_inv_path;

    static void SetUpTestSuite() {
        std::cout << "AI2PotNodeCalculatorTest (TestSuite) is setting up...\n";
    }

    static void TearDownTestSuite() {
        std::cout << "AI2PotNodeCalculatorTest (TestSuite) is tearing down...\n";
    }

    void SetUp() override {
        node_rank = 0;
        pt_path = "/data/home/liuhanyu/mycode/AI2Pot/test/test_data/lmp_api/ai2pot_libtorch.pt";
        maxvol_matrix_inv_path = "/data/home/liuhanyu/mycode/AI2Pot/test/test_data/lmp_api/maxvol_matrix_inv.pt";

        // Establish neighbor list
        num_atoms = 12;
        basis_vectors[0][0] = 3.1903157348;
        basis_vectors[0][1] = 5.5257885468;
        basis_vectors[0][2] = 0.0000000000;
        basis_vectors[1][0] = -6.3806307800;
        basis_vectors[1][1] = 0.0000000000;
        basis_vectors[1][2] = 0.0000000000;
        basis_vectors[2][0] = 0.0000000000;
        basis_vectors[2][1] = 0.0000000000;
        basis_vectors[2][2] = 23.1297687334;

        // 42: 0;  16: 1
        type_map[0] = 42;
        type_map[1] = 16;
        atomic_numbers[0] = 0;
        atomic_numbers[1] = 1;
        atomic_numbers[2] = 1;
        atomic_numbers[3] = 0;
        atomic_numbers[4] = 1;
        atomic_numbers[5] = 1;
        atomic_numbers[6] = 0;
        atomic_numbers[7] = 1;
        atomic_numbers[8] = 1;
        atomic_numbers[9] = 0; 
        atomic_numbers[10] = 1;
        atomic_numbers[11] = 1;

        frac_coords[0][0] = 0.333333333333;
        frac_coords[0][1] = 0.166666666667;
        frac_coords[0][2] = 0.500000000000;
        frac_coords[1][0] = 0.166666666667;
        frac_coords[1][1] = 0.333333333333;
        frac_coords[1][2] = 0.432343276548;
        frac_coords[2][0] = 0.166666666667;
        frac_coords[2][1] = 0.333333333333;
        frac_coords[2][2] = 0.567656723452;
        frac_coords[3][0] = 0.333333333333;
        frac_coords[3][1] = 0.666666666667;
        frac_coords[3][2] = 0.500000000000;
        frac_coords[4][0] = 0.166666666667;
        frac_coords[4][1] = 0.833333333333;
        frac_coords[4][2] = 0.432343276548;
        frac_coords[5][0] = 0.166666666667;
        frac_coords[5][1] = 0.833333333333;
        frac_coords[5][2] = 0.567656723452;
        frac_coords[6][0] = 0.833333333333;
        frac_coords[6][1] = 0.166666666667;
        frac_coords[6][2] = 0.500000000000;
        frac_coords[7][0] = 0.666666666667;
        frac_coords[7][1] = 0.333333333333;
        frac_coords[7][2] = 0.432343276548;
        frac_coords[8][0] = 0.666666666667;
        frac_coords[8][1] = 0.333333333333;
        frac_coords[8][2] = 0.567656723452;
        frac_coords[9][0] = 0.833333333333;
        frac_coords[9][1] = 0.666666666667;
        frac_coords[9][2] = 0.500000000000;
        frac_coords[10][0] = 0.666666666667;
        frac_coords[10][1] = 0.833333333333;
        frac_coords[10][2] = 0.432343276548;
        frac_coords[11][0] = 0.666666666667;
        frac_coords[11][1] = 0.833333333333;
        frac_coords[11][2] = 0.567656723452;

        rcut = 5.0;
        bin_size_xyz[0] = 2.5;
        bin_size_xyz[1] = 2.5;
        bin_size_xyz[2] = 2.5;
        pbc_xyz[0] = true;
        pbc_xyz[1] = true;
        pbc_xyz[2] = true;

        structure = ai2pot::Structure<real>(num_atoms, basis_vectors, atomic_numbers, frac_coords, false);
        neighbor_list = ai2pot::NeighborList<real>(structure, rcut, bin_size_xyz, pbc_xyz, true);

        inum = 12;
        umax_num_neigh_atoms = 200;
        ilist = (int*)malloc(sizeof(int) * inum);
        numneigh = (int*)malloc(sizeof(int) * inum);
        firstneigh = (int*)malloc(sizeof(int) * inum * umax_num_neigh_atoms);
        rcs = (real*)malloc(sizeof(real) * inum * umax_num_neigh_atoms * 3);
        types = (int*)malloc(sizeof(int) * inum);
        neighbor_list.find_info4mlff(
            inum,
            ilist,
            numneigh,
            firstneigh,
            rcs,
            types,
            nghost,
            umax_num_neigh_atoms);

        lmp2model_index = (int*)malloc(sizeof(int) * 3);
        lmp2model_index[0] = 0;
        lmp2model_index[1] = 1;
        lmp2model_index[2] = 2;
        
        firstneigh_2d = (int **)malloc(sizeof(int*) * inum);
        for (int ii=0; ii<inum; ii++)
            firstneigh_2d[ii] = (int*)malloc(sizeof(int) * umax_num_neigh_atoms);
        for (int ii=0; ii<inum; ii++)
            for (int jj=0; jj<numneigh[ii]; jj++)
                firstneigh_2d[ii][jj] = firstneigh[ii*umax_num_neigh_atoms + jj];
        
        x = (double **)malloc(sizeof(double*) * inum);
        for (int ii=0; ii<inum; ii++)
            x[ii] = (double*)malloc(sizeof(double) * 3);
        for (int ii=0; ii<inum; ii++)
            for (int aa=0; aa<3; aa++)
                x[ii][aa] = structure.get_cart_coords()[ii][aa];
    }

    void TearDown() override {
        free(ilist);
        free(numneigh);
        free(firstneigh);
        free(rcs);
        free(types);
        free(lmp2model_index);

        for (int ii=0; ii<inum; ii++)
            free(firstneigh_2d[ii]);
        free(firstneigh_2d);
    }
};  // class : AI2PotNodeCalculatortest


TEST_F(AI2PotNodeCalculatorTest, constructor)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    std::cout << node_calculator.potential_type << std::endl;
}


TEST_F(AI2PotNodeCalculatorTest, predict_ef)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    node_calculator.construct_mlff_input(
        inum,
        ilist,
        numneigh,
        firstneigh_2d,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);
    torch::autograd::variable_list nblist_info = node_calculator.get_mlff_input();
    torch::autograd::variable_list output = node_calculator.predict_ef(
        nblist_info[0],
        nblist_info[1],
        nblist_info[2],
        nblist_info[3],
        nblist_info[4],
        nblist_info[5],
        nblist_info[6]);
    
    at::Tensor betot_tensor = output[0];
    at::Tensor bforce_tensor = output[1];

    std::cout << betot_tensor << std::endl;
}


TEST_F(AI2PotNodeCalculatorTest, predict_efv)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    node_calculator.construct_mlff_input(
        inum,
        ilist,
        numneigh,
        firstneigh_2d,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);
    torch::autograd::variable_list nblist_info = node_calculator.get_mlff_input();
    torch::autograd::variable_list output = node_calculator.predict_efv(
        nblist_info[0],
        nblist_info[1],
        nblist_info[2],
        nblist_info[3],
        nblist_info[4],
        nblist_info[5],
        nblist_info[6]);
    
    at::Tensor betot_tensor = output[0];
    at::Tensor bforce_tensor = output[1];
    at::Tensor bvirial_tensor = output[2];

    std::cout << betot_tensor << std::endl;
}



TEST_F(AI2PotNodeCalculatorTest, load_maxvol_matrix_inv)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank, maxvol_matrix_inv_path);
    std::cout << node_calculator.maxvol_matrix_inv.sizes() << std::endl;
}



TEST_F(AI2PotNodeCalculatorTest, predict_gamma_global)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank, maxvol_matrix_inv_path);
    node_calculator.construct_mlff_input(
        inum,
        ilist,
        numneigh,
        firstneigh_2d,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);
    torch::autograd::variable_list nblist_info = node_calculator.get_mlff_input();
    at::Tensor maxvol_matrix_inv_tensor = node_calculator.load_matrix_matrix_inv(maxvol_matrix_inv_path);

    torch::autograd::variable_list output = node_calculator.predict_gamma_global(
        nblist_info[0],
        nblist_info[1],
        nblist_info[2],
        nblist_info[3],
        nblist_info[4],
        nblist_info[5],
        nblist_info[6]);
    
    std::cout << "\t1.1. Global gamma = " << output[0] << std::endl;
}



TEST_F(AI2PotNodeCalculatorTest, predict_gamma_local)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank, maxvol_matrix_inv_path);
    node_calculator.construct_mlff_input(
        inum,
        ilist,
        numneigh,
        firstneigh_2d,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);
    torch::autograd::variable_list nblist_info = node_calculator.get_mlff_input();
    at::Tensor maxvol_matrix_inv_tensor = node_calculator.load_matrix_matrix_inv(maxvol_matrix_inv_path);

    torch::autograd::variable_list output = node_calculator.predict_gamma_local(
        nblist_info[0],
        nblist_info[1],
        nblist_info[2],
        nblist_info[3],
        nblist_info[4],
        nblist_info[5],
        nblist_info[6]);
    
    std::cout << "\t1.1. Local gamma = " << output[0] << std::endl;    
}



TEST_F(AI2PotNodeCalculatorTest, get_potential_type)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    std::string potential_type = node_calculator.get_potential_type();

    std::cout << "\t1. Potential type = " << potential_type << std::endl;
}


TEST_F(AI2PotNodeCalculatorTest, get_cutoff)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    double cutoff = node_calculator.get_cutoff();

    printf("\t1. cutoff of potential = %.3f\n", cutoff);
}


TEST_F(AI2PotNodeCalculatorTest, get_type_map)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    const int* type_map = node_calculator.get_type_map();

    printf("\t1. type_map: ");
    for (int ii=0; ii<3; ii++)
        printf("%d, ", type_map[ii]);
    printf("\n");
}


TEST_F(AI2PotNodeCalculatorTest, get_umax_num_neigh_atoms)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    int umax_num_neigh_atoms = node_calculator.get_umax_num_neigh_atoms();

    printf("\t1. umax_num_neigh_atoms = %d\n", umax_num_neigh_atoms);
}


TEST_F(AI2PotNodeCalculatorTest, construct_mlff_input)
{
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank);
    
    node_calculator.construct_mlff_input(
        inum,
        ilist,
        numneigh,
        firstneigh_2d,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);
    
    torch::autograd::variable_list output = node_calculator.get_mlff_input();

    std::cout << "\t1. bilist_tensor = " << output[1] << std::endl;
}


TEST_F(AI2PotNodeCalculatorTest, calculate_local_gamma_for_clmp) {
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank, maxvol_matrix_inv_path);
    node_calculator.construct_mlff_input(
        inum,
        ilist,
        numneigh,
        firstneigh_2d,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);

    double local_gamma = 0;
    node_calculator.calculate_local_gamma_for_clmp(local_gamma);

    std::cout << "\t1. local gamma = " << local_gamma << std::endl;
}


TEST_F(AI2PotNodeCalculatorTest, calculate_global_gamma_for_clmp) {
    AI2PotNodeCalculator node_calculator = AI2PotNodeCalculator(pt_path, node_rank, maxvol_matrix_inv_path);
    node_calculator.construct_mlff_input(
        inum,
        ilist,
        numneigh,
        firstneigh_2d,
        x,
        types,
        nghost,
        lmp2model_index,
        NEIGHMASK);

    double global_gamma = 0;
    node_calculator.calculate_global_gamma_for_clmp(global_gamma);

    std::cout << "\t1. global gamma = " << global_gamma << std::endl;
}


int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
