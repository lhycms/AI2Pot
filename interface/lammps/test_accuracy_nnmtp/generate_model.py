"""Generate a deterministic NNMTP TorchScript model for the LAMMPS tests.

The weights are deliberately small so that the 1-step accuracy comparison and
the 300 K MD runs stay in a well-behaved regime; the compute cost of the model
(mtp level, 30 neurons) is identical to any other parameter set.

Run on a machine with ai2pot importable:

    AI2POT_PATH=/path/to/AI2Pot python generate_model.py [--level 18] [--out model.pt]
"""

import argparse
import os

import torch

from ai2pot.models.mtp.nn_mtp import NNMtp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, default=16)
    parser.add_argument("--out", default="")
    parser.add_argument("--weight-scale", type=float, default=1.0,
                        help="multiplies coeffs/w0/w1 to vary the force scale")
    parser.add_argument("--rmax", type=float, default=5.0)
    parser.add_argument("--rmin", type=float, default=0.0)
    parser.add_argument("--zbl-rmax", type=float, default=0.0)
    parser.add_argument("--zbl-typewise-factor", type=float, default=0.7)
    args = parser.parse_args()

    torch.manual_seed(20261212)
    model = NNMtp(type_map=[32, 51, 52],          # Ge, Sb, Te
                  umax_num_neigh_atoms=200,
                  fit_virial=True,
                  mtp_level=args.level,
                  chebyshev_size=8,
                  num_neurons=30,
                  rmax=args.rmax,
                  rmin=args.rmin,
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
        "ai2pot_nnmtp_libtorch.pt")
    scripted.save(out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
