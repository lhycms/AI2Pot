### AI2Pot configuration
CCFLAGS =	-g -O3 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0

LIB =
LIB += -L$(AI2POT_ROOT)/_lib
LIB += -Wl,-rpath,$(AI2POT_ROOT)/_lib
LIB += -lclmp_calculator
