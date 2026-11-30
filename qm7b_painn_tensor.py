"""PaiNN tensor features and SchNetPack's gated polarizability head for QM7b.

Inputs are concatenated molecules. z contains contiguous element type IDs, pos is
in angstrom, edge_index contains both directions (receiver, sender) without self
edges, and batch contains molecule IDs starting at zero. The caller supplies the
3 Å graph. Passing atomic_numbers sets the origin to each molecule's center of
mass. Without a mapping the geometric centroid is used.
"""
import torch
from torch import nn

from painn_torsion import BondPaiNN, properties
from schnetpack.atomistic import Polarizability


class PaiNNTensorFeatures(nn.Module):
    """Two interactions and four scalar/vector channels from the benchmark PaiNN."""

    def __init__(self, n_elements, *, atomic_numbers=None):
        super().__init__()
        self.representation = BondPaiNN(range(n_elements)).representation
        masses = torch.ones(n_elements, dtype=torch.float64)
        if atomic_numbers is not None:
            from ase.data import atomic_masses
            if len(atomic_numbers) != n_elements:
                raise ValueError("atomic_numbers must list one atomic number per mapped element")
            masses = torch.as_tensor([atomic_masses[z] for z in atomic_numbers], dtype=torch.float64)
        self.register_buffer("mass_by_type", masses)

    def hidden(self, z, pos, edge_index, batch):
        receiver, sender = edge_index
        outputs = self.representation({
            properties.Z: z,
            properties.Rij: pos[sender] - pos[receiver],
            properties.idx_i: receiver,
            properties.idx_j: sender,
        })
        n_molecules = torch.bincount(batch).numel()
        mass = self.mass_by_type[z].to(pos.dtype)
        sums = pos.new_zeros(n_molecules, 3).index_add(0, batch, mass[:, None] * pos)
        totals = pos.new_zeros(n_molecules).index_add(0, batch, mass)
        centers = sums / totals.clamp_min(torch.finfo(pos.dtype).tiny)[:, None]
        centered = pos - centers[batch]
        return outputs["scalar_representation"], outputs["vector_representation"], centered

    def components(self, z, pos, edge_index, batch):
        """Return scalar, traceless tensor, and trace/3 contributions for each channel.

        Each tensor channel plus its trace/3 times I recovers v⊗r + r⊗v.
        """
        h, vectors, centered = self.hidden(z, pos, edge_index, batch)
        products = vectors.transpose(1, 2).unsqueeze(-1) * centered[:, None, None, :]
        tensors = products + products.transpose(-1, -2)
        trace = tensors.diagonal(dim1=-2, dim2=-1).sum(-1) / 3
        eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
        return h, tensors - trace[:, :, None, None] * eye, trace

    def forward(self, z, pos, edge_index, batch):
        h, traceless, _ = self.components(z, pos, edge_index, batch)
        return h, traceless


class PaiNNPolarizability(nn.Module):
    """Native SchNetPack gated scalar/vector readout, yielding [molecules, 3, 3]."""

    def __init__(self, n_elements, *, atomic_numbers=None):
        super().__init__()
        self.features = PaiNNTensorFeatures(n_elements, atomic_numbers=atomic_numbers)
        self.head = Polarizability(n_in=4, n_layers=2)

    def forward(self, z, pos, edge_index, batch):
        h, vectors, centered = self.features.hidden(z, pos, edge_index, batch)
        # SchNetPack infers the number of molecules from the last atom's ID.
        order = batch.argsort(stable=True)
        outputs = self.head({
            properties.R: centered[order],
            properties.idx_m: batch[order],
            "scalar_representation": h[order],
            "vector_representation": vectors[order],
        })
        return outputs[properties.polarizability]
