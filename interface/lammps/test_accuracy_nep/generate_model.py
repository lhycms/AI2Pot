"""Generate a deterministic NEP TorchScript model for the LAMMPS tests.

The architecture follows the trained checkpoint in lightning_logs/nep
(7 radial, 5 angular, l_max 4, 30 neurons, rmax 6/6); chebyshev_size defaults
to 8 (the common default of the MTP/NNMTP/NEP models). The weights are small
so the 1-step accuracy comparison and the 300 K MD runs stay well-behaved.

    AI2POT_PATH=/path/to/AI2Pot python generate_model.py [--rmax 6 ...]
"""

import argparse
import os

import torch

from ai2pot.models.nep.nep import Nep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    parser.add_argument("--n-radial-basis", type=int, default=7)
    parser.add_argument("--n-angular-basis", type=int, default=5)
    parser.add_argument("--l-max", type=int, default=4)
    parser.add_argument("--chebyshev-size", type=int, default=8)
    parser.add_argument("--num-neurons", type=int, default=30)
    parser.add_argument("--rmax-radial", type=float, default=6.0)
    parser.add_argument("--rmax-angular", type=float, default=6.0)
    parser.add_argument("--zbl-rmax", type=float, default=0.0)
    parser.add_argument("--zbl-typewise-factor", type=float, default=0.7)
    parser.add_argument("--weight-scale", type=float, default=1.0,
                        help="multiplies coeffs/w0/w1 to vary the force scale")
    args = parser.parse_args()

    torch.manual_seed(20261212)
    model = Nep(type_map=[32, 51, 52],          # Ge, Sb, Te
                umax_num_neigh_atoms=200,
                fit_virial=True,
                n_radial_basis=args.n_radial_basis,
                n_angular_basis=args.n_angular_basis,
                l_max=args.l_max,
                chebyshev_size=args.chebyshev_size,
                num_neurons=args.num_neurons,
                rmax_radial=args.rmax_radial,
                rmax_angular=args.rmax_angular,
                zbl_rmax=args.zbl_rmax,
                zbl_typewise_factor=args.zbl_typewise_factor)
    model.to(torch.float32)

    scale = args.weight_scale
    with torch.no_grad():
        model.coeffs_tensor.copy_(scale * 0.05 * torch.randn_like(model.coeffs_tensor))
        model.w0_tensor.copy_(scale * 0.02 * torch.randn_like(model.w0_tensor))
        model.b0_tensor.normal_(mean=0.0, std=0.01)
        model.w1_tensor.copy_(scale * 0.1 * torch.randn_like(model.w1_tensor))
        model.type_bias_tensor.zero_()
        model.q_scaler_tensor.fill_(1.0)

    model.eval()
    with torch.no_grad():
        scripted = torch.jit.script(model)
        scripted = torch.jit.freeze(scripted)

    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "ai2pot_nep_libtorch.pt")
    scripted.save(out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
