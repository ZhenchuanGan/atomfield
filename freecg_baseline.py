"""Run the upstream FreeCG block and energy head on the benchmark's fixed graphs."""
from importlib.metadata import version
import os
from pathlib import Path

import torch
from torch import nn
from torch_geometric.data import Data
import yaml

from freecg.models.model import create_model


EPOCHS = 64
BATCH_SIZE = 4
LEARNING_RATE = 0.001
LAYERS = 3
CHANNELS = 64
GROUPS = 8
UPSTREAM = "0d0626ed05e5fc7a2bd8e91afa285c8e6851b780"


class FixedDistance(nn.Module):
    def forward(self, pos, batch):
        edges = self.edge_index
        vectors = pos[edges[0]] - pos[edges[1]]
        # The supplied graph places one self-loop per atom after the non-self edges.
        distances = torch.linalg.vector_norm(vectors[:-len(pos)].clone(), dim=1)
        return edges, torch.cat((distances, pos.new_zeros(len(pos)))), vectors


class FreeCGEnergy(nn.Module):
    def __init__(self, species, types, cutoff, energy_scale):
        super().__init__()
        source = Path(os.environ["ATOMFIELD_FREECG_SOURCE"])
        config = yaml.safe_load((source / "configs/default_configs.yml").read_text())
        config.update(num_layers=LAYERS, embedding_dimension=CHANNELS, num_groups=GROUPS,
                      num_edges_eachgroup=CHANNELS//GROUPS, max_z=int(max(species))+1,
                      cutoff=cutoff, derivative=False)
        self.network = create_model(config, std=torch.scalar_tensor(energy_scale))
        self.network.representation_model.distance = FixedDistance()
        numbers = torch.as_tensor(species, device=types.device)
        self.register_buffer("z", numbers[types], persistent=False)
        self.settings = dict(upstream_commit=UPSTREAM, torch_geometric=version("torch-geometric"),
                             e3nn=version("e3nn"), layers=LAYERS, features=CHANNELS, groups=GROUPS,
                             abstract_edges_per_group=CHANNELS//GROUPS, heads=config["num_heads"],
                             lmax=config["lmax"], radial_bases=config["num_rbf"],
                             energy_scale=energy_scale, pretrained=False)

    def forward(self, coords, graphs):
        batch, atoms, _ = coords.shape
        offset = atoms * torch.arange(batch, device=coords.device)
        edges = torch.cat([graph + start for graph, start in zip(graphs, offset)], dim=1)
        loops = torch.arange(batch*atoms, device=coords.device).expand(2, -1)
        self.network.representation_model.distance.edge_index = torch.cat((edges, loops), dim=1)
        prediction, _ = self.network(Data(
            z=self.z.repeat(batch), pos=coords.flatten(0, 1),
            batch=torch.arange(batch, device=coords.device).repeat_interleave(atoms),
        ))
        return prediction.reshape(batch)
