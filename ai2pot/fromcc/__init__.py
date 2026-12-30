# Copyright (C) 2025 Hanyu Liu
#
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of AI2Pot.
#
# AI2Pot is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as
# published by the Free Software Foundation, version 3 of the License.
#
# AI2Pot is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with AI2Pot. If not, see <https://www.gnu.org/licenses/>.


import os
import torch
import platform
import sys
import importlib.resources


# 1. Device
IS_DARWIN: bool = platform.system() == "Darwin"


# 2. Environment Variable
#       - AI2POT_PATH
#       - ai2pot_lib_dir
def _get_ai2pot_path():
    ai2pot_path: str = os.getenv("AI2POT_PATH")
    if (ai2pot_path):
        return ai2pot_path
    else:
        return str(importlib.resources.files("ai2pot"))

def _get_ai2pot_lib_dir():
    ai2pot_path: str = os.getenv("AI2POT_PATH")
    if (ai2pot_path):
        return os.path.join(ai2pot_path, "source", "build", "lib")
    else:
        return str(importlib.resources.files("ai2pot").joinpath("_lib"))

ai2pot_path: str = _get_ai2pot_path()
ai2pot_lib_dir:str = _get_ai2pot_lib_dir()



# 3. Register CPython operators
if os.getenv("AI2POT_PATH"):
    for lib_name in ("nblist", "gst"):
        sys.path.append(os.path.join(ai2pot_lib_dir, lib_name))
else:
    sys.path.append(ai2pot_lib_dir)
import nblist
import gst



# 4. Register Torch operators. Lightning can enable NVML-based checks.
# Probe once for this import, not once per shared library.
_LOAD_CUDA = not IS_DARWIN and torch.cuda.is_available()
if not IS_DARWIN:
    ### Part 2.1. fituils
    fitutils_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "fitutils") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    fitutils_bind_cpu_so_path: str = os.path.join(fitutils_lib_dir, "libfitutils_bind_cpu.so")
    torch.ops.load_library(fitutils_bind_cpu_so_path)
    if _LOAD_CUDA:
        fitutils_bind_cuda_so_path = os.path.join(fitutils_lib_dir, "libfitutils_bind_cuda.so")
        torch.ops.load_library(fitutils_bind_cuda_so_path)
    # name
    targetStatisticsOp = torch.ops.fitutils.targetStatisticsOp
    allTypeDescriptorsStatisticsOp = torch.ops.fitutils.allTypeDescriptorsStatisticsOp
    eachTypeDescriptorsStatisticsOp = torch.ops.fitutils.eachTypeDescriptorsStatisticsOp
    allTypeDescriptorsMaxminOp = torch.ops.fitutils.allTypeDescriptorsMaxminOp

    ### Part 2.2. deepmd
    #deepmd_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "deepmd") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    #envMatrixOp_bind_so_path:str = os.path.join(deepmd_lib_dir, "libenvMatrixOp_bind.so")
    #torch.ops.load_library(envMatrixOp_bind_so_path)
    # name `envMatrixOp`
    #envMatrixOp = torch.ops.deepmd.EnvMatrixOp


    ### Part 2.3. mtpr
    mtpr_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "mtpr") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    mtpr_bind_cpu_so_path: str = os.path.join(mtpr_lib_dir, "libmtpr_bind_cpu.so")
    torch.ops.load_library(mtpr_bind_cpu_so_path)
    if _LOAD_CUDA:
        mtpr_bind_cuda_so_path: str = os.path.join(mtpr_lib_dir, "libmtpr_bind_cuda.so")
        torch.ops.load_library(mtpr_bind_cuda_so_path)
    # name
    coeffsSchmidtOrthOp = torch.ops.mtpr.CoeffsSchmidtOrthOp
    linMatrixLinVectorOp = torch.ops.mtpr.LinMatrixLinVectorOp
    mtpParamOp = torch.ops.mtpr.mtpParamOp
    linearMtpToLossOp = torch.ops.mtpr.linearMtpToLossOp
    linearMtpToEFLossOp = torch.ops.mtpr.linearMtpToEFLossOp
    linearMtpToEFVOp = torch.ops.mtpr.linearMtpToEFVOp
    linearMtpToEFOp = torch.ops.mtpr.linearMtpToEFOp
    linearMtpToEsitesOp = torch.ops.mtpr.linearMtpToEsitesOp
    linearMtpToDescriptorsOp = torch.ops.mtpr.linearMtpToDescriptorsOp
    linearMtpToEsitesJacobianOp = torch.ops.mtpr.linearMtpToEsitesJacobianOp
    # Action
    torch.ops.mtpr.set_ai2pot_path(ai2pot_path)


    ### Part 2.4. nnmtp
    nnmtp_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "nnmtp") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    nnmtp_bind_so_path: str = os.path.join(nnmtp_lib_dir, "libnnmtp_bind_cpu.so")
    torch.ops.load_library(nnmtp_bind_so_path)
    if _LOAD_CUDA:
        nnmtp_bind_cuda_so_path: str = os.path.join(nnmtp_lib_dir, "libnnmtp_bind_cuda.so")
        torch.ops.load_library(nnmtp_bind_cuda_so_path)
    # name
    nnMtpParamOp = torch.ops.nnmtp.mtpParamOp
    nnMtpToEFLossOp = torch.ops.nnmtp.nnMtpToEFLossOp
    nnMtpToLossOp = torch.ops.nnmtp.nnMtpToLossOp
    nnMtpToEFOp = torch.ops.nnmtp.nnMtpToEFOp
    nnMtpToEFVOp = torch.ops.nnmtp.nnMtpToEFVOp
    nnMtpToDescriptorsOp = torch.ops.nnmtp.nnMtpToDescriptorsOp
    # Action
    torch.ops.nnmtp.set_ai2pot_path(ai2pot_path)


    ### Part 2.5. nep
    nep_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "nep") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    nep_bind_cpu_so_path: str = os.path.join(nep_lib_dir, "libnep_bind_cpu.so")
    torch.ops.load_library(nep_bind_cpu_so_path)
    if _LOAD_CUDA:
        nep_bind_cuda_so_path: str = os.path.join(nep_lib_dir, "libnep_bind_cuda.so")
        torch.ops.load_library(nep_bind_cuda_so_path)
    # name
    nepToEFOp = torch.ops.nep.nepToEFOp
    nepToEFVOp = torch.ops.nep.nepToEFVOp
    nepToEFLossOp = torch.ops.nep.nepToEFLossOp
    nepToLossOp = torch.ops.nep.nepToLossOp
    nepToDescriptorsOp = torch.ops.nep.nepToDescriptorsOp

else:
    ### Part 2.1. fituils
    fitutils_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "fitutils") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    fitutils_bind_cpu_so_path: str = os.path.join(fitutils_lib_dir, "libfitutils_bind_cpu.dylib")
    torch.ops.load_library(fitutils_bind_cpu_so_path)
    # name
    targetStatisticsOp = torch.ops.fitutils.targetStatisticsOp
    allTypeDescriptorsStatisticsOp = torch.ops.fitutils.allTypeDescriptorsStatisticsOp
    eachTypeDescriptorsStatisticsOp = torch.ops.fitutils.eachTypeDescriptorsStatisticsOp
    allTypeDescriptorsMaxminOp = torch.ops.fitutils.allTypeDescriptorsMaxminOp

    ### Part 2.2. deepmd
    #deepmd_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "deepmd") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    #envMatrixOp_bind_so_path:str = os.path.join(deepmd_lib_dir, "libenvMatrixOp_bind.dylib")
    #torch.ops.load_library(envMatrixOp_bind_so_path)
    # name `envMatrixOp`
    #envMatrixOp = torch.ops.deepmd.EnvMatrixOp


    ### Part 2.3. mtpr
    mtpr_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "mtpr") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    mtpr_bind_cpu_so_path: str = os.path.join(mtpr_lib_dir, "libmtpr_bind_cpu.dylib")
    torch.ops.load_library(mtpr_bind_cpu_so_path)
    # name
    coeffsSchmidtOrthOp = torch.ops.mtpr.CoeffsSchmidtOrthOp
    linMatrixLinVectorOp = torch.ops.mtpr.LinMatrixLinVectorOp
    mtpParamOp = torch.ops.mtpr.mtpParamOp
    linearMtpToLossOp = torch.ops.mtpr.linearMtpToLossOp
    linearMtpToEFLossOp = torch.ops.mtpr.linearMtpToEFLossOp
    linearMtpToEFVOp = torch.ops.mtpr.linearMtpToEFVOp
    linearMtpToEFOp = torch.ops.mtpr.linearMtpToEFOp
    linearMtpToEsitesOp = torch.ops.mtpr.linearMtpToEsitesOp
    linearMtpToDescriptorsOp = torch.ops.mtpr.linearMtpToDescriptorsOp
    linearMtpToEsitesJacobianOp = torch.ops.mtpr.linearMtpToEsitesJacobianOp
    # Action
    torch.ops.mtpr.set_ai2pot_path(ai2pot_path)


    ### Part 2.4. nnmtp
    nnmtp_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "nnmtp") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    nnmtp_bind_so_path: str = os.path.join(nnmtp_lib_dir, "libnnmtp_bind_cpu.dylib")
    torch.ops.load_library(nnmtp_bind_so_path)
    # name
    nnMtpParamOp = torch.ops.nnmtp.mtpParamOp
    nnMtpToEFLossOp = torch.ops.nnmtp.nnMtpToEFLossOp
    nnMtpToLossOp = torch.ops.nnmtp.nnMtpToLossOp
    nnMtpToEFOp = torch.ops.nnmtp.nnMtpToEFOp
    nnMtpToEFVOp = torch.ops.nnmtp.nnMtpToEFVOp
    nnMtpToDescriptorsOp = torch.ops.nnmtp.nnMtpToDescriptorsOp
    # Action
    torch.ops.nnmtp.set_ai2pot_path(ai2pot_path)


    ### Part 2.5. nep
    nep_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "nep") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
    nep_bind_cpu_so_path: str = os.path.join(nep_lib_dir, "libnep_bind_cpu.dylib")
    torch.ops.load_library(nep_bind_cpu_so_path)
    # name
    nepToEFOp = torch.ops.nep.nepToEFOp
    nepToEFVOp = torch.ops.nep.nepToEFVOp
    nepToEFLossOp = torch.ops.nep.nepToEFLossOp
    nepToLossOp = torch.ops.nep.nepToLossOp
    nepToDescriptorsOp = torch.ops.nep.nepToDescriptorsOp


# 5. mtpr_rt (optional, CUDA-only)
mtpr_rt_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "mtpr_rt") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
mtpr_rt_bind_cuda_so_path: str = os.path.join(mtpr_rt_lib_dir, "libmtpr_rt_bind_cuda.so")
if _LOAD_CUDA and os.path.exists(mtpr_rt_bind_cuda_so_path):
    torch.ops.load_library(mtpr_rt_bind_cuda_so_path)
    linearMtpToEFVOpRt = torch.ops.mtpr_rt.linearMtpToEFVOp_rt
    linearMtpToEFOpRt = torch.ops.mtpr_rt.linearMtpToEFOp_rt
else:
    linearMtpToEFVOpRt = None
    linearMtpToEFOpRt = None


# Optional CUDA training operators. CPU-only installations keep the original loss.
mtpr_tt_lib_dir = (os.path.join(ai2pot_lib_dir, "descriptor", "mtpr_tt")
                   if os.getenv("AI2POT_PATH") else ai2pot_lib_dir)
mtpr_tt_path = os.path.join(mtpr_tt_lib_dir, "libmtpr_tt_bind_cuda.so")
if _LOAD_CUDA and os.path.exists(mtpr_tt_path):
    torch.ops.load_library(mtpr_tt_path)
    mtpr_tt = torch.ops.mtpr_tt
else:
    mtpr_tt = None


mtpr_evo_lib_dir = (os.path.join(ai2pot_lib_dir, "descriptor", "mtpr_evo")
                    if os.getenv("AI2POT_PATH") else ai2pot_lib_dir)
mtpr_evo_path = os.path.join(mtpr_evo_lib_dir, "libmtpr_evo_bind_cuda.so")
if _LOAD_CUDA and os.path.exists(mtpr_evo_path):
    torch.ops.load_library(mtpr_evo_path)
    mtpr_evo = torch.ops.mtpr_evo
else:
    mtpr_evo = None


nnmtp_tt_lib_dir = (os.path.join(ai2pot_lib_dir, "descriptor", "nnmtp_tt")
                   if os.getenv("AI2POT_PATH") else ai2pot_lib_dir)
nnmtp_tt_path = os.path.join(nnmtp_tt_lib_dir, "libnnmtp_tt_bind_cuda.so")
if _LOAD_CUDA and os.path.exists(nnmtp_tt_path):
    torch.ops.load_library(nnmtp_tt_path)
    nnmtp_tt = torch.ops.nnmtp_tt
else:
    nnmtp_tt = None


nep_tt_lib_dir = (os.path.join(ai2pot_lib_dir, "descriptor", "nep_tt")
                   if os.getenv("AI2POT_PATH") else ai2pot_lib_dir)
nep_tt_path = os.path.join(nep_tt_lib_dir, "libnep_tt_bind_cuda.so")
if _LOAD_CUDA and os.path.exists(nep_tt_path):
    torch.ops.load_library(nep_tt_path)
    nep_tt = torch.ops.nep_tt
else:
    nep_tt = None


# 6. nnmtp_rt (optional, CUDA-only)
nnmtp_rt_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "nnmtp_rt") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
nnmtp_rt_bind_cuda_so_path: str = os.path.join(nnmtp_rt_lib_dir, "libnnmtp_rt_bind_cuda.so")
if _LOAD_CUDA and os.path.exists(nnmtp_rt_bind_cuda_so_path):
    torch.ops.load_library(nnmtp_rt_bind_cuda_so_path)
    nnMtpToEFVOpRt = torch.ops.nnmtp_rt.nnMtpToEFVOp_rt
    nnMtpToEFOpRt = torch.ops.nnmtp_rt.nnMtpToEFOp_rt
else:
    nnMtpToEFVOpRt = None
    nnMtpToEFOpRt = None


# 7. nep_rt (optional, CUDA-only)
nep_rt_lib_dir:str = os.path.join(ai2pot_lib_dir, "descriptor", "nep_rt") if os.getenv("AI2POT_PATH") else ai2pot_lib_dir
nep_rt_bind_cuda_so_path: str = os.path.join(nep_rt_lib_dir, "libnep_rt_bind_cuda.so")
if _LOAD_CUDA and os.path.exists(nep_rt_bind_cuda_so_path):
    torch.ops.load_library(nep_rt_bind_cuda_so_path)
    nepToEFVOpRt = torch.ops.nep_rt.nepToEFVOp_rt
    nepToEFOpRt = torch.ops.nep_rt.nepToEFOp_rt
else:
    nepToEFVOpRt = None
    nepToEFOpRt = None
