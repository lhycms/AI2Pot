### AI2Pot-RT Kokkos configuration
### (CCFLAGS are owned by the Kokkos machine makefile; only link flags here.)
### The engine library is installed by `pip install ai2pot` into
### $(AI2POT_ROOT)/_lib (AI2POT_ROOT = the installed ai2pot package).

LIB =
LIB += -L$(AI2POT_ROOT)/_lib
LIB += -Wl,-rpath,$(AI2POT_ROOT)/_lib
LIB += -lai2pot_rt_lammps
# clmp_calculator transitively loads libmtpr_bind_cpu/cuda.so, which register
# the mtpr::* torch operators referenced by the TorchScript model.
LIB += -lclmp_calculator
