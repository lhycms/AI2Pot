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


from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from ._training_tt import training_loss_tt
from ai2pot.fromcc import (
    mtpParamOp,
    nnmtp_tt,
    nnMtpToLossOp,
    nnMtpToEFLossOp,
    nnMtpToDescriptorsOp,
    nnMtpToEFVOpRt,
    nnMtpToEFOpRt)


class NNMtp(nn.Module):
    """Use use_tt=True to select the CUDA loss in forward during training.
    Explicit predict_* methods always select the requested implementation.
    """

    def __init__(self,
                 type_map: List[int],
                 umax_num_neigh_atoms: int = 200,
                 fit_virial: bool = False,
                 mtp_level: int = 16,
                 chebyshev_size: int = 8,
                 num_neurons: int = 30,
                 rmax: float = 5.0,
                 rmin: float = 0.0,
                 zbl_rmax: float = 0.0,
                 zbl_typewise_factor: float = 0.7,
                 zbl_cks_list: Optional[List[float]] = None,
                 zbl_dks_list: Optional[List[float]] = None,
                 use_tt: bool = False):
        super(NNMtp, self).__init__()
        assert(mtp_level <= 20)

        self.mtp_level: int = mtp_level
        self.register_buffer(
            name="type_map_tensor",
            tensor=torch.as_tensor(type_map, dtype=torch.int32))
        self.ntypes: int = len(type_map)
        self.chebyshev_size: int = chebyshev_size
        self.num_neurons: int = num_neurons
        self.rmax: float = rmax
        self.rmin: float = rmin
        self.umax_num_neigh_atoms: int = umax_num_neigh_atoms
        self.fit_virial: bool = fit_virial
        self.use_tt = use_tt
        self.zbl_rmax: float = zbl_rmax
        self.zbl_typewise_factor: float = zbl_typewise_factor
        self._init_zbl_params(zbl_cks_list=zbl_cks_list,
                              zbl_dks_list=zbl_dks_list)
        
        mtp_param_info: List[torch.Tensor] = mtpParamOp(self.mtp_level)
        self.register_buffer(name="alpha_moments_count_tensor", tensor=mtp_param_info[0])
        self.alpha_moments_count: int = mtp_param_info[0].item()
        self.register_buffer(name="alpha_index_basic_tensor", tensor=mtp_param_info[1])
        self.register_buffer(name="alpha_index_times_tensor", tensor=mtp_param_info[2])
        self.register_buffer(name="alpha_moment_mapping_tensor", tensor=mtp_param_info[3])
        self.register_buffer(name="nmus_tensor", tensor=mtp_param_info[6])
        self.nmus: int = mtp_param_info[6].item()
        self.num_descriptors: int = self.alpha_moment_mapping_tensor.size()[0]
        self.num_coeffs: int = self.ntypes * self.ntypes * self.nmus * self.chebyshev_size
        
        ### Init ###
        coeffs_tensor: torch.Tensor = torch.empty(self.ntypes*self.ntypes*self.nmus*self.chebyshev_size)
        r1: torch.Tensor = 0.1 * torch.randn(self.num_coeffs, device=coeffs_tensor.device)
        r2: torch.Tensor = torch.rand(self.num_coeffs, device=coeffs_tensor.device)
        coeffs_tensor.copy_(r1 + r2)
        self.register_parameter(name="coeffs_tensor", param=nn.Parameter(data=coeffs_tensor))
        
        w0_tensor: torch.Tensor = torch.Tensor(self.ntypes*self.num_descriptors*self.num_neurons)
        init_w0_std: torch.Tensor = (2.0 / (self.num_descriptors + self.num_neurons)) ** 0.5
        nn.init.normal_(w0_tensor, mean=0.0, std=init_w0_std)
        self.register_parameter(name="w0_tensor", param=nn.Parameter(data=w0_tensor))
        
        b0_tensor: torch.Tensor = torch.Tensor(self.ntypes*self.num_neurons)
        nn.init.normal_(b0_tensor, mean=0.0, std=0.01)
        self.register_parameter(name="b0_tensor", param=nn.Parameter(data=b0_tensor))

        w1_tensor: torch.Tensor = torch.Tensor(self.ntypes*self.num_neurons)
        init_w1_std: torch.Tensor = (2.0 / (self.num_neurons + 1)) ** 0.5
        nn.init.normal_(w1_tensor, mean=0.0, std=init_w1_std)
        self.register_parameter(name="w1_tensor", param=nn.Parameter(data=w1_tensor))
        
        type_bias_tensor: torch.Tensor = torch.empty(self.ntypes)
        nn.init.normal_(type_bias_tensor, mean=0.0, std=1.0)
        self.register_parameter(name="type_bias_tensor", param=nn.Parameter(data=type_bias_tensor))
        ### Init ###
        
        q_scaler_tensor: torch.Tensor = torch.ones(self.num_descriptors, dtype=torch.float32)
        self.register_buffer("q_scaler_tensor", tensor=q_scaler_tensor)
        
        # Conversion
        self.register_buffer(
            name="conv_energy_tensor",
            tensor=torch.tensor(1.0, device=coeffs_tensor.device))
        self.register_buffer(
            name="conv_length_tensor",
            tensor=torch.tensor(1.0, device=coeffs_tensor.device))
        

    def _init_zbl_params(self,
                         zbl_cks_list: Optional[List[float]],
                         zbl_dks_list: Optional[List[float]]):
        if (zbl_cks_list is None) or (zbl_dks_list is None):
            single_zbl_ck_tensor: torch.Tensor = torch.tensor([0.18175, 0.50986, 0.28022, 0.02817])
            single_zbl_dk_tensor: torch.Tensor = torch.tensor([3.1998, 0.94229, 0.4029, 0.20162])
            zbl_cks_tensor: torch.Tensor = single_zbl_ck_tensor.repeat(self.ntypes * self.ntypes)
            zbl_dks_tensor: torch.Tensor = single_zbl_dk_tensor.repeat(self.ntypes * self.ntypes)
            self.register_buffer("zbl_cks_tensor", tensor=zbl_cks_tensor)
            self.register_buffer("zbl_dks_tensor", tensor=zbl_dks_tensor)
        else:
            zbl_cks_tensor: torch.Tensor = torch.tensor(zbl_cks_list, dtype=torch.float32)
            zbl_dks_tensor: torch.Tensor = torch.tensor(zbl_dks_list, dtype=torch.float32)
            assert(zbl_cks_tensor.numel() == self.ntypes*self.ntypes*4)
            assert(zbl_dks_tensor.numel() == self.ntypes*self.ntypes*4)
            self.register_buffer("zbl_cks_tensor", tensor=zbl_cks_tensor)
            self.register_buffer("zbl_dks_tensor", tensor=zbl_dks_tensor)


    def get_num_descriptors(self):
        return self.alpha_moment_mapping_tensor.size()[0]
    

    def get_num_temp_moments(self):
        return self.alpha_moments_count
    

    @torch.jit.ignore
    def forward(self, *args, **kwargs):
        if self.fit_virial:
            predict = self.predict_loss_tt if self.use_tt else self.predict_loss
        else:
            predict = self.predict_ef_loss_tt if self.use_tt else self.predict_ef_loss
        return predict(*args, **kwargs)

    @torch.jit.ignore
    def predict_loss(self,
                     e_weight: float,
                     f_weight: float,
                     v_weight: float,
                     betot_dft_tensor: torch.Tensor,
                     bforce_dft_tensor: torch.Tensor,
                     bvirial_dft_tensor: torch.Tensor,
                     binum_tensor: torch.Tensor,
                     bilist_tensor: torch.Tensor,
                     bnumneigh_tensor: torch.Tensor,
                     bfirstneigh_tensor: torch.Tensor,
                     brcs_tensor: torch.Tensor,
                     btypes_tensor: torch.Tensor,
                     bnghost_tensor: torch.Tensor):
        #
        conv_energy: float = self.conv_energy_tensor.item()
        conv_length: float = self.conv_length_tensor.item()
        conv_force: float = conv_energy / conv_length
        conv_virial: float = conv_energy

        betot_dft_tensor_norm: torch.Tensor = betot_dft_tensor * conv_energy
        bforce_dft_tensor_norm: torch.Tensor = bforce_dft_tensor * conv_force
        bvirial_dft_tensor_norm: torch.Tensor = bvirial_dft_tensor * conv_virial
        brcs_tensor_norm: torch.Tensor = brcs_tensor * conv_length

        rmax_norm: float = self.rmax * conv_length
        rmin_norm: float = self.rmin * conv_length
        zbl_rmax_norm: float = self.zbl_rmax * conv_length
        zbl_typewise_factor_norm: float = self.zbl_typewise_factor * conv_length

        type_bias_norm: torch.Tensor = self.type_bias_tensor * conv_energy
        zbl_cks_norm: torch.Tensor = self.zbl_cks_tensor * conv_length * conv_energy
        zbl_dks_norm: torch.Tensor = self.zbl_dks_tensor / conv_length
        
        #
        bmse_tensor, e_rmse_tensor, f_rmse_tensor, v_rmse_tensor = nnMtpToLossOp(
            e_weight,
            f_weight,
            v_weight,
            betot_dft_tensor_norm,
            bforce_dft_tensor_norm,
            bvirial_dft_tensor_norm,
            self.chebyshev_size,
            self.coeffs_tensor,
            self.w0_tensor,
            self.b0_tensor,
            self.w1_tensor,
            type_bias_norm,
            self.alpha_moments_count,
            self.alpha_index_basic_tensor,
            self.alpha_index_times_tensor,
            self.alpha_moment_mapping_tensor,
            self.nmus,
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor_norm,
            btypes_tensor,
            self.type_map_tensor,
            bnghost_tensor[0].item(),
            rmax_norm,
            rmin_norm,
            self.q_scaler_tensor,
            zbl_rmax_norm,
            zbl_typewise_factor_norm,
            zbl_cks_norm,
            zbl_dks_norm)
        bmse_tensor: torch.Tensor
        e_rmse_tensor: torch.Tensor
        f_rmse_tensor: torch.Tensor
        v_rmse_tensor: torch.Tensor
        
        #
        e_rmse_tensor = e_rmse_tensor / conv_energy
        f_rmse_tensor = f_rmse_tensor / conv_force
        v_rmse_tensor = v_rmse_tensor / conv_virial
        
        return bmse_tensor, e_rmse_tensor, f_rmse_tensor, v_rmse_tensor


    @torch.jit.ignore
    def predict_ef_loss(self,
                        e_weight: float,
                        f_weight: float,
                        betot_dft_tensor: torch.Tensor,
                        bforce_dft_tensor: torch.Tensor,
                        binum_tensor: torch.Tensor,
                        bilist_tensor: torch.Tensor,
                        bnumneigh_tensor: torch.Tensor,
                        bfirstneigh_tensor: torch.Tensor,
                        brcs_tensor: torch.Tensor,
                        btypes_tensor: torch.Tensor,
                        bnghost_tensor: torch.Tensor):
        #
        conv_energy: float = self.conv_energy_tensor.item()
        conv_length: float = self.conv_length_tensor.item()
        conv_force: float = conv_energy / conv_length
        
        betot_dft_tensor_norm: torch.Tensor = betot_dft_tensor * conv_energy
        bforce_dft_tensor_norm: torch.Tensor = bforce_dft_tensor * conv_force
        brcs_tensor_norm: torch.Tensor = brcs_tensor * conv_length

        rmax_norm: float = self.rmax * conv_length
        rmin_norm: float = self.rmin * conv_length
        zbl_rmax_norm: float = self.zbl_rmax * conv_length
        zbl_typewise_factor_norm: float = self.zbl_typewise_factor * conv_length

        type_bias_norm: torch.Tensor = self.type_bias_tensor * conv_energy
        zbl_cks_norm: torch.Tensor = self.zbl_cks_tensor * conv_length * conv_energy
        zbl_dks_norm: torch.Tensor = self.zbl_dks_tensor / conv_length
        
        #
        bmse_tensor, e_rmse_tensor, f_rmse_tensor = nnMtpToEFLossOp(
            e_weight,
            f_weight,
            betot_dft_tensor_norm,
            bforce_dft_tensor_norm,
            self.chebyshev_size,
            self.coeffs_tensor,
            self.w0_tensor,
            self.b0_tensor,
            self.w1_tensor,
            type_bias_norm,
            self.alpha_moments_count,
            self.alpha_index_basic_tensor,
            self.alpha_index_times_tensor,
            self.alpha_moment_mapping_tensor,
            self.nmus,
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor_norm,
            btypes_tensor,
            self.type_map_tensor,
            bnghost_tensor[0].item(),
            rmax_norm,
            rmin_norm,
            self.q_scaler_tensor,
            zbl_rmax_norm,
            zbl_typewise_factor_norm,
            zbl_cks_norm,
            zbl_dks_norm)
        bmse_tensor: torch.Tensor
        e_rmse_tensor: torch.Tensor
        f_rmse_tensor: torch.Tensor

        #
        e_rmse_tensor = e_rmse_tensor / conv_energy
        f_rmse_tensor = f_rmse_tensor / conv_force
        
        return bmse_tensor, e_rmse_tensor, f_rmse_tensor
    

    @torch.jit.ignore
    def predict_loss_tt(self,
                        e_weight: float,
                        f_weight: float,
                        v_weight: float,
                        betot_dft_tensor: torch.Tensor,
                        bforce_dft_tensor: torch.Tensor,
                        bvirial_dft_tensor: torch.Tensor,
                        binum_tensor: torch.Tensor,
                        bilist_tensor: torch.Tensor,
                        bnumneigh_tensor: torch.Tensor,
                        bfirstneigh_tensor: torch.Tensor,
                        brcs_tensor: torch.Tensor,
                        btypes_tensor: torch.Tensor,
                        bnghost_tensor: torch.Tensor):
        """CUDA training loss with the same inputs and outputs as predict_loss."""
        return training_loss_tt(
            self, nnmtp_tt, 1.0, (self.w0_tensor, self.b0_tensor, self.w1_tensor),
            e_weight, f_weight, v_weight, betot_dft_tensor, bforce_dft_tensor,
            bvirial_dft_tensor, binum_tensor, bilist_tensor, bnumneigh_tensor,
            bfirstneigh_tensor, brcs_tensor, btypes_tensor, bnghost_tensor)

    @torch.jit.ignore
    def predict_ef_loss_tt(self,
                           e_weight: float,
                           f_weight: float,
                           betot_dft_tensor: torch.Tensor,
                           bforce_dft_tensor: torch.Tensor,
                           binum_tensor: torch.Tensor,
                           bilist_tensor: torch.Tensor,
                           bnumneigh_tensor: torch.Tensor,
                           bfirstneigh_tensor: torch.Tensor,
                           brcs_tensor: torch.Tensor,
                           btypes_tensor: torch.Tensor,
                           bnghost_tensor: torch.Tensor):
        """CUDA training loss with the same inputs and outputs as predict_ef_loss."""
        return training_loss_tt(
            self, nnmtp_tt, 1.0, (self.w0_tensor, self.b0_tensor, self.w1_tensor),
            e_weight, f_weight, 0.0, betot_dft_tensor, bforce_dft_tensor,
            None, binum_tensor, bilist_tensor, bnumneigh_tensor,
            bfirstneigh_tensor, brcs_tensor, btypes_tensor, bnghost_tensor)

    @torch.jit.export
    def predict_efv(self,
                    binum_tensor: torch.Tensor,
                    bilist_tensor: torch.Tensor,
                    bnumneigh_tensor: torch.Tensor,
                    bfirstneigh_tensor: torch.Tensor,
                    brcs_tensor: torch.Tensor,
                    btypes_tensor: torch.Tensor,
                    bnghost_tensor: torch.Tensor):
        #
        conv_energy: float = float( self.conv_energy_tensor.item() )
        conv_length: float = float( self.conv_length_tensor.item() )
        conv_force: float = conv_energy / conv_length
        conv_virial: float = conv_energy

        brcs_tensor_norm: torch.Tensor = brcs_tensor * conv_length

        rmax_norm: float = self.rmax * conv_length
        rmin_norm: float = self.rmin * conv_length
        zbl_rmax_norm: float = self.zbl_rmax * conv_length
        zbl_typewise_factor_norm: float = self.zbl_typewise_factor * conv_length

        type_bias_norm: torch.Tensor = self.type_bias_tensor * conv_energy
        zbl_cks_norm: torch.Tensor = self.zbl_cks_tensor * conv_length * conv_energy
        zbl_dks_norm: torch.Tensor = self.zbl_dks_tensor / conv_length
        
        #
        betot_tensor, bforce_tensor, bvirial_tensor = torch.ops.nnmtp.nnMtpToEFVOp(
            self.chebyshev_size,
            self.coeffs_tensor,
            self.w0_tensor,
            self.b0_tensor,
            self.w1_tensor,
            type_bias_norm,
            self.alpha_moments_count,
            self.alpha_index_basic_tensor,
            self.alpha_index_times_tensor,
            self.alpha_moment_mapping_tensor,
            self.nmus,
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor_norm,
            btypes_tensor,
            self.type_map_tensor,
            bnghost_tensor[0].item(),
            rmax_norm,
            rmin_norm,
            self.q_scaler_tensor,
            zbl_rmax_norm,
            zbl_typewise_factor_norm,
            zbl_cks_norm,
            zbl_dks_norm)
        
        #
        betot_tensor = betot_tensor / conv_energy
        bforce_tensor = bforce_tensor / conv_force
        bvirial_tensor = bvirial_tensor / conv_virial
        
        return betot_tensor, bforce_tensor, bvirial_tensor


    @torch.jit.export
    def predict_ef(self,
                   binum_tensor: torch.Tensor,
                   bilist_tensor: torch.Tensor,
                   bnumneigh_tensor: torch.Tensor,
                   bfirstneigh_tensor: torch.Tensor,
                   brcs_tensor: torch.Tensor,
                   btypes_tensor: torch.Tensor,
                   bnghost_tensor: torch.Tensor):
        #
        conv_energy: float = float( self.conv_energy_tensor.item() )
        conv_length: float = float( self.conv_length_tensor.item() )
        conv_force: float = conv_energy / conv_length

        brcs_tensor_norm: torch.Tensor = brcs_tensor * conv_length

        rmax_norm: float = self.rmax * conv_length
        rmin_norm: float = self.rmin * conv_length
        zbl_rmax_norm: float = self.zbl_rmax * conv_length
        zbl_typewise_factor_norm: float = self.zbl_typewise_factor * conv_length

        type_bias_norm: torch.Tensor = self.type_bias_tensor * conv_energy
        zbl_cks_norm: torch.Tensor = self.zbl_cks_tensor * conv_length * conv_energy
        zbl_dks_norm: torch.Tensor = self.zbl_dks_tensor / conv_length
        
        #
        betot_tensor, bforce_tensor= torch.ops.nnmtp.nnMtpToEFOp(
            self.chebyshev_size,
            self.coeffs_tensor,
            self.w0_tensor,
            self.b0_tensor,
            self.w1_tensor,
            type_bias_norm,
            self.alpha_moments_count,
            self.alpha_index_basic_tensor,
            self.alpha_index_times_tensor,
            self.alpha_moment_mapping_tensor,
            self.nmus,
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor_norm,
            btypes_tensor,
            self.type_map_tensor,
            bnghost_tensor[0].item(),
            rmax_norm,
            rmin_norm,
            self.q_scaler_tensor,
            zbl_rmax_norm,
            zbl_typewise_factor_norm,
            zbl_cks_norm,
            zbl_dks_norm)
        
        #
        betot_tensor = betot_tensor / conv_energy
        bforce_tensor = bforce_tensor / conv_force

        return betot_tensor, bforce_tensor


    @torch.jit.ignore
    def predict_efv_rt(self,
                       binum_tensor: torch.Tensor,
                       bilist_tensor: torch.Tensor,
                       bnumneigh_tensor: torch.Tensor,
                       bfirstneigh_tensor: torch.Tensor,
                       brcs_tensor: torch.Tensor,
                       btypes_tensor: torch.Tensor,
                       bnghost_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (nnMtpToEFVOpRt is None):
            raise RuntimeError(
                "predict_efv_rt() requires the CUDA build of the nnmtp_rt extension."
            )
        #
        conv_energy: float = float( self.conv_energy_tensor.item() )
        conv_length: float = float( self.conv_length_tensor.item() )
        conv_force: float = conv_energy / conv_length
        conv_virial: float = conv_energy

        brcs_tensor_norm: torch.Tensor = brcs_tensor * conv_length

        rmax_norm: float = self.rmax * conv_length
        rmin_norm: float = self.rmin * conv_length
        zbl_rmax_norm: float = self.zbl_rmax * conv_length
        zbl_typewise_factor_norm: float = self.zbl_typewise_factor * conv_length

        type_bias_norm: torch.Tensor = self.type_bias_tensor * conv_energy
        zbl_cks_norm: torch.Tensor = self.zbl_cks_tensor * conv_length * conv_energy
        zbl_dks_norm: torch.Tensor = self.zbl_dks_tensor / conv_length

        #
        betot_tensor, bforce_tensor, bvirial_tensor = nnMtpToEFVOpRt(
            self.chebyshev_size,
            self.coeffs_tensor,
            self.w0_tensor,
            self.b0_tensor,
            self.w1_tensor,
            type_bias_norm,
            self.num_neurons,
            self.alpha_moments_count,
            self.alpha_index_basic_tensor,
            self.alpha_index_times_tensor,
            self.alpha_moment_mapping_tensor,
            self.nmus,
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor_norm,
            btypes_tensor,
            self.type_map_tensor,
            bnghost_tensor[0].item(),
            rmax_norm,
            rmin_norm,
            self.q_scaler_tensor,
            zbl_rmax_norm,
            zbl_typewise_factor_norm,
            zbl_cks_norm,
            zbl_dks_norm)

        #
        betot_tensor = betot_tensor / conv_energy
        bforce_tensor = bforce_tensor / conv_force
        bvirial_tensor = bvirial_tensor / conv_virial

        return betot_tensor, bforce_tensor, bvirial_tensor


    @torch.jit.ignore
    def predict_ef_rt(self,
                      binum_tensor: torch.Tensor,
                      bilist_tensor: torch.Tensor,
                      bnumneigh_tensor: torch.Tensor,
                      bfirstneigh_tensor: torch.Tensor,
                      brcs_tensor: torch.Tensor,
                      btypes_tensor: torch.Tensor,
                      bnghost_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if (nnMtpToEFOpRt is None):
            raise RuntimeError(
                "predict_ef_rt() requires the CUDA build of the nnmtp_rt extension."
            )
        #
        conv_energy: float = float( self.conv_energy_tensor.item() )
        conv_length: float = float( self.conv_length_tensor.item() )
        conv_force: float = conv_energy / conv_length

        brcs_tensor_norm: torch.Tensor = brcs_tensor * conv_length

        rmax_norm: float = self.rmax * conv_length
        rmin_norm: float = self.rmin * conv_length
        zbl_rmax_norm: float = self.zbl_rmax * conv_length
        zbl_typewise_factor_norm: float = self.zbl_typewise_factor * conv_length

        type_bias_norm: torch.Tensor = self.type_bias_tensor * conv_energy
        zbl_cks_norm: torch.Tensor = self.zbl_cks_tensor * conv_length * conv_energy
        zbl_dks_norm: torch.Tensor = self.zbl_dks_tensor / conv_length

        #
        betot_tensor, bforce_tensor = nnMtpToEFOpRt(
            self.chebyshev_size,
            self.coeffs_tensor,
            self.w0_tensor,
            self.b0_tensor,
            self.w1_tensor,
            type_bias_norm,
            self.num_neurons,
            self.alpha_moments_count,
            self.alpha_index_basic_tensor,
            self.alpha_index_times_tensor,
            self.alpha_moment_mapping_tensor,
            self.nmus,
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor_norm,
            btypes_tensor,
            self.type_map_tensor,
            bnghost_tensor[0].item(),
            rmax_norm,
            rmin_norm,
            self.q_scaler_tensor,
            zbl_rmax_norm,
            zbl_typewise_factor_norm,
            zbl_cks_norm,
            zbl_dks_norm)

        #
        betot_tensor = betot_tensor / conv_energy
        bforce_tensor = bforce_tensor / conv_force

        return betot_tensor, bforce_tensor


    @torch.no_grad()
    def predict_descriptors(self,
                            binum_tensor: torch.Tensor,
                            bilist_tensor: torch.Tensor,
                            bnumneigh_tensor: torch.Tensor,
                            bfirstneigh_tensor: torch.Tensor,
                            brcs_tensor: torch.Tensor,
                            btypes_tensor: torch.Tensor,
                            bnghost_tensor: torch.Tensor):
        #
        conv_length: float = self.conv_length_tensor.item()

        brcs_tensor_norm: torch.Tensor = brcs_tensor * conv_length

        rmax_norm: float = self.rmax * conv_length
        rmin_norm: float = self.rmin * conv_length
        
        #
        bdescriptors_tensor: torch.Tensor = nnMtpToDescriptorsOp(
            self.chebyshev_size,
            self.coeffs_tensor,
            self.alpha_moments_count,
            self.alpha_index_basic_tensor,
            self.alpha_index_times_tensor,
            self.alpha_moment_mapping_tensor,
            self.nmus,
            binum_tensor,
            bilist_tensor,
            bnumneigh_tensor,
            bfirstneigh_tensor,
            brcs_tensor_norm,
            btypes_tensor,
            self.type_map_tensor,
            bnghost_tensor[0].item(),
            rmax_norm,
            rmin_norm)[0]
        
        return bdescriptors_tensor
    