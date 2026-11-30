"""Frozen PaiNN atomic scalar channels for the small QM9 polarizability probe."""
import numpy as np
import torch

from init_field_provenance import state_fingerprint
from painn_torsion import BondPaiNN, properties


def painn_atom_channels(seed, z, pos, species):
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("Match the benchmark initialization with the default FP32 dtype")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        representation = BondPaiNN(species).representation
    fingerprint = state_fingerprint(representation.state_dict())
    representation.double().eval().requires_grad_(False)
    types, features = [], []
    with torch.no_grad():
        for atoms, coords in zip(z, pos):
            real = atoms != 0
            xyz = torch.from_numpy(coords[real]).double()
            kind = np.searchsorted(species, atoms[real])
            delta = xyz[None, :, :] - xyz[:, None, :]
            edges = delta.square().sum(-1) < 3.0**2
            edges.fill_diagonal_(False)
            i, j = edges.nonzero(as_tuple=True)
            inputs = {
                properties.Z: torch.from_numpy(kind),
                properties.Rij: delta[i, j],
                properties.idx_i: i,
                properties.idx_j: j,
            }
            h = representation(inputs)["scalar_representation"]
            types.append(kind)
            features.append(h.numpy())
    return types, features, fingerprint
