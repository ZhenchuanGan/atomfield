"""Adapter for the official NequIP 0.6.2 energy model in the QM9 benchmark."""

import torch
from torch import nn
from nequip.data import AtomicDataDict as Keys
from nequip.model import EnergyModel, SimpleIrrepsConfig


class NequIPEnergy(nn.Module):
    """NequIP convolutions with four features per allowed irrep."""

    def __init__(self, num_elements: int, average_neighbors: float, cutoff: float, *,
                 l_max: int = 1, num_layers: int = 2):
        super().__init__()
        self.cutoff = cutoff
        config = dict(
            num_types=num_elements, num_features=4, num_layers=num_layers, l_max=l_max, parity=True,
            r_max=cutoff, avg_num_neighbors=average_neighbors, num_basis=8,
            invariant_layers=1, invariant_neurons=8,
        )
        SimpleIrrepsConfig(config)
        self.network = EnergyModel(config, initialize=True)

    def forward(self, z, pos, batch):
        # Neighbor membership is discrete; NequIP recomputes differentiable
        # edge vectors from pos once the graph is built. No periodic images.
        with torch.no_grad():
            delta = pos[:, None] - pos[None, :]
            adjacent = delta.square().sum(-1) < self.cutoff**2
            adjacent &= batch[:, None] == batch[None, :]
            adjacent.fill_diagonal_(False)
            edges = adjacent.nonzero().T.contiguous()
            counts = torch.bincount(batch)
            ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        data = {
            Keys.POSITIONS_KEY: pos, Keys.ATOM_TYPE_KEY: z[:, None],
            Keys.EDGE_INDEX_KEY: edges, Keys.BATCH_KEY: batch, Keys.BATCH_PTR_KEY: ptr,
        }
        return self.network(data)[Keys.TOTAL_ENERGY_KEY].reshape(-1)


def build_model(num_elements: int, average_neighbors: float, cutoff: float = 3.0):
    return NequIPEnergy(num_elements, average_neighbors, cutoff)
