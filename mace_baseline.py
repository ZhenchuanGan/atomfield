"""Official MACE energy model on the same nonperiodic graphs as the other baselines."""
import numpy as np
import torch
from torch import nn

# e3nn 0.4.4 stores Python slices in its bundled Wigner-constant tensors.
with torch.serialization.safe_globals([slice]):
    import e3nn
    from e3nn import o3
    import mace
    from mace import modules


EPOCHS = 64
BATCH_SIZE = 4
LEARNING_RATE = 0.01
CHANNELS = 16
HIDDEN = "16x0e + 16x1o + 16x2e"
MAX_ELL = 2
CORRELATION = 3


class MaceEnergy(nn.Module):
    def __init__(self, species, types, avg_neighbors, cutoff):
        super().__init__()
        radial_mlp = [32, 32, 32]
        self.network = modules.ScaleShiftMACE(
            r_max=cutoff, num_bessel=8, num_polynomial_cutoff=5, max_ell=MAX_ELL,
            interaction_cls=modules.RealAgnosticResidualInteractionBlock,
            interaction_cls_first=modules.RealAgnosticResidualInteractionBlock,
            num_interactions=2, num_elements=len(species), hidden_irreps=o3.Irreps(HIDDEN),
            MLP_irreps=o3.Irreps(f"{CHANNELS}x0e"),
            atomic_energies=np.zeros(len(species)), avg_num_neighbors=avg_neighbors,
            atomic_numbers=species.tolist(), correlation=CORRELATION, gate=nn.functional.silu,
            radial_MLP=radial_mlp, atomic_inter_scale=1., atomic_inter_shift=0.,
        )
        self.register_buffer("attrs", nn.functional.one_hot(types, len(species)).float(), persistent=False)
        self.settings = dict(
            mace=mace.__version__, e3nn=e3nn.__version__, model="ScaleShiftMACE", layers=2,
            hidden_irreps=HIDDEN, max_ell=MAX_ELL, correlation=CORRELATION,
            radial_bases=8, cutoff_polynomial_order=5, radial_mlp=radial_mlp,
            pretrained=False, accelerated_tensor_products=False,
        )

    def forward(self, coords, edges):
        batch, atoms, _ = coords.shape
        offset = atoms * torch.arange(batch, device=coords.device)
        edge_index = torch.cat([graph + start for graph, start in zip(edges, offset)], dim=1)
        data = {
            "positions": coords.flatten(0, 1),
            "edge_index": edge_index,
            "node_attrs": self.attrs.repeat(batch, 1),
            "batch": torch.arange(batch, device=coords.device).repeat_interleave(atoms),
            "ptr": atoms * torch.arange(batch + 1, device=coords.device),
            "cell": coords.new_zeros((batch, 3, 3)),
            "shifts": coords.new_zeros((edge_index.shape[1], 3)),
        }
        return self.network(data, compute_force=False)["energy"]
