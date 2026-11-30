"""Load the pinned Microsoft ViSNet implementation and its aspirin recipe."""
import hashlib
import importlib.metadata
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import torch
import yaml

RUNTIME = Path(__file__).resolve().parents[1] / "data/freecg_paper/runtime"
SOURCE = RUNTIME / "visnet-source"
RECIPE = "examples/ViSNet-rMD17.yml"
COMMIT = "497efaa190ee6f6cbc6030710c44208a01ece52d"


def load_official():
    commit = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"Unexpected ViSNet commit {commit}, expected {COMMIT}")
    subprocess.run(["git", "-C", str(SOURCE), "diff", "--quiet", "HEAD", "--", "visnet", RECIPE], check=True)
    raw = (SOURCE / RECIPE).read_bytes()
    sys.path.insert(0, str(RUNTIME / "visnet-deps"))
    sys.path.insert(0, str(SOURCE))
    provenance = dict(repository="https://github.com/microsoft/AI2BMD", commit=commit, recipe=RECIPE,
                      recipe_sha256=hashlib.sha256(raw).hexdigest(), radius_graph="pyg_lib.ops.radius",
                      pyg_lib=importlib.metadata.version("pyg_lib"),
                      pyg=importlib.metadata.version("torch-geometric"))
    return yaml.safe_load(raw), provenance


def _radius_graph(x, r, batch, loop, max_num_neighbors):
    """Map the current PyG radius kernel to the upstream source-to-target contract."""
    from pyg_lib.ops import radius

    # ViSNet receives contiguous rows of atoms grouped by molecule.
    _, counts = torch.unique_consecutive(batch, return_counts=True)
    ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    query_reference = radius(x.detach(), x.detach(), r, ptr, ptr, max_num_neighbors,
                             ignore_same_index=not loop)
    return query_reference.flip(0)


class ViSNetEnergy(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, z, pos, group):
        from torch_geometric.data import Data

        energy, _ = self.network(Data(z=z, pos=pos, batch=group))
        return energy.flatten()


def build_visnet(config):
    # The pinned release imports the former torch_cluster name in models/utils.py.
    # PyG moved this operator to pyg_lib in the local PyTorch 2.12 runtime.
    import torch_geometric.nn  # load PyG before providing the old import name

    old_module = sys.modules.get("torch_cluster")
    radius_module = ModuleType("torch_cluster")
    radius_module.radius_graph = _radius_graph
    sys.modules["torch_cluster"] = radius_module
    try:
        from visnet.models.model import create_model

        network = create_model({**config, "derivative": False})
    finally:
        if old_module is None:
            sys.modules.pop("torch_cluster", None)
        else:
            sys.modules["torch_cluster"] = old_module
    return ViSNetEnergy(network)
