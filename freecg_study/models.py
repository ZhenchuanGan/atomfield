"""Four molecular backbones on the same nonperiodic radius graph."""
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

SPECIES = np.array([1, 6, 7, 8, 9])
MASS = [1.008, 12.011, 14.007, 15.999, 18.998403163]


def pooled(values, batch):
    return values.new_zeros((batch.size, *values.shape[1:])).index_add(0, batch.group, values)


def features_to_property(charge, vector, task, batch):
    if task not in ("mu", "r2"):
        return pooled(charge, batch)
    mass = batch.pos.new_tensor(MASS)[batch.types]
    center = pooled(batch.pos * mass[:, None], batch) / pooled(mass, batch)[:, None]
    relative = batch.pos - center[batch.group]
    if task == "r2":
        return pooled(charge * relative.square().sum(1), batch)
    return torch.linalg.vector_norm(pooled(charge[:, None] * relative + vector, batch), dim=1)


class Batch:
    def __init__(self, z, pos, device, cutoff, with_forces):
        self.size = len(pos)
        valid = z > 0
        lengths = valid.sum(1)
        self.z = torch.tensor(z[valid].astype(np.int64), device=device)
        self.types = torch.tensor(np.searchsorted(SPECIES, z[valid]), device=device)
        self.ptr = torch.tensor(np.r_[0, lengths.cumsum()], device=device)
        self.group = torch.tensor(np.repeat(np.arange(len(z)), lengths), device=device)
        self.pos = torch.as_tensor(np.ascontiguousarray(pos[valid]), device=device).requires_grad_(with_forces)
        # Match the CUDA radius search: visit source atom indices in order, self
        # eligible, stop after 32 entries for each receiver.
        delta = pos[:, :, None] - pos[:, None, :]
        near = ((delta*delta).sum(-1) < cutoff**2) & valid[:, :, None] & valid[:, None, :]
        near &= np.cumsum(near, axis=2) <= 32
        mol, recv, send = near.nonzero()
        start = np.r_[0, lengths.cumsum()][mol]
        graph = np.stack((send + start, recv + start))
        self.all_edges = torch.tensor(graph, device=device)
        self.edges_cpu = torch.from_numpy(graph[:, send != recv].copy())
        self.edges = self.edges_cpu.to(device)


class AtomField(nn.Module):
    def __init__(self, cutoff, task):
        super().__init__()
        from large_field_energy import build_large_field
        self.field = build_large_field(len(SPECIES), "shared")
        self.field.plan_device = "cpu"
        self.field.base.field.cutoff = cutoff
        self.field.base.readout.requires_grad_(False)
        self.field.base.element_bias.requires_grad_(False)
        self.field.offset.requires_grad_(False)
        self.coeff = nn.Parameter(torch.empty(len(SPECIES), 42))
        nn.init.normal_(self.coeff, std=.01)
        self.bias = nn.Parameter(torch.zeros(len(SPECIES)))
        self.register_buffer("pairs", torch.triu_indices(4, 4), persistent=False)
        self.task = task
        if task == "mu":
            self.local = nn.Parameter(torch.zeros(len(SPECIES), 4))

    def forward(self, b):
        plan = self.field.prepare_topology(b.types, b.edges_cpu.flip(0))
        with torch.set_grad_enabled(torch.is_grad_enabled() or self.task == "mu"):
            offset = torch.zeros_like(b.pos, requires_grad=True) if self.task == "mu" else None
            h, *smooth = self.field.atomic_channels(b.types, b.pos, plan, probe_variance=(.25**2, .5**2, .85**2),
                                                     evaluation_offset=offset)
            diff = [v-h for v in smooth]
            i, j = self.pairs
            features = torch.cat((h, h[:,i]*h[:,j], *diff, (h[:,:,None]*diff[1][:,None,:]).flatten(1)), 1)
            q = (features * self.coeff[b.types]).sum(1) + self.bias[b.types]
            vec = 0.
            if self.task == "mu":
                moment = [torch.autograd.grad(smooth[1][:,k].sum(), offset, retain_graph=True,
                                              create_graph=self.training)[0] for k in range(4)]
                vec = .25 * (torch.stack(moment,1) * self.local[b.types,:,None]).sum(1)
            return features_to_property(q, vec, self.task, b)


class PaiNNModel(nn.Module):
    def __init__(self, cutoff, task):
        super().__init__()
        from painn_torsion import PaiNN, BesselRBF, CosineCutoff
        self.rep = PaiNN(n_atom_basis=128, n_interactions=3, radial_basis=BesselRBF(20, cutoff),
                         cutoff_fn=CosineCutoff(cutoff))
        self.head = nn.Sequential(nn.Linear(128,64), nn.SiLU(), nn.Linear(64,1))
        self.task = task
        if task == "mu":
            self.vec = nn.Linear(128,1,bias=False)

    def forward(self, b):
        from schnetpack import properties as p
        j, i = b.edges
        x = self.rep({p.Z:b.z,p.Rij:b.pos[j]-b.pos[i],p.idx_i:i,p.idx_j:j,p.idx_m:b.group})
        vec = self.vec(x["vector_representation"]).squeeze(-1) if self.task == "mu" else 0.
        return features_to_property(self.head(x["scalar_representation"]).flatten(), vec, self.task, b)


class MACEModel(nn.Module):
    def __init__(self, cutoff, task, neighbors):
        super().__init__()
        from mace_baseline import modules, o3
        self.net = modules.ScaleShiftMACE(r_max=cutoff,num_bessel=8,num_polynomial_cutoff=5,max_ell=3,
            interaction_cls=modules.RealAgnosticResidualInteractionBlock,
            interaction_cls_first=modules.RealAgnosticInteractionBlock,
            num_interactions=2,num_elements=len(SPECIES),hidden_irreps=o3.Irreps("256x0e+256x1o+256x2e"),
            MLP_irreps=o3.Irreps("16x0e"),atomic_energies=np.zeros(len(SPECIES)),avg_num_neighbors=neighbors,
            atomic_numbers=SPECIES.tolist(),correlation=3,gate=nn.functional.silu,radial_MLP=[64,64,64],
            atomic_inter_scale=1.,atomic_inter_shift=0.)
        self.task = task
        if task == "mu":
            self.vec = nn.Linear(256,1,bias=False)

    def forward(self,b):
        data = dict(positions=b.pos,edge_index=b.edges,node_attrs=nn.functional.one_hot(b.types,len(SPECIES)).float(),
                    batch=b.group,ptr=b.ptr,cell=b.pos.new_zeros((b.size*3,3)),shifts=b.pos.new_zeros((b.edges.shape[1],3)))
        prediction = self.net(data, compute_force=False, training=self.training)
        if self.task not in ("mu","r2"):
            return prediction["energy"].reshape(-1)
        vec = 0.
        if self.task == "mu":
            vectors = prediction["node_feats"][:,256:1024].reshape(-1,256,3)
            vec = self.vec(vectors.transpose(1,2)).squeeze(-1)
        return features_to_property(prediction["node_energy"].flatten(),vec,self.task,b)


class Distance(nn.Module):
    def forward(self, pos, group):
        i, j = self.graph
        v = pos[i] - pos[j]
        nonself = i != j
        dist = pos.new_zeros(i.shape)
        dist[nonself] = torch.linalg.vector_norm(v[nonself],dim=1)
        return self.graph, dist, v


class FreeCGModel(nn.Module):
    def __init__(self, cutoff, task, qm9):
        super().__init__()
        import yaml
        from freecg.models.model import create_model
        source = Path(os.environ["ATOMFIELD_FREECG_SOURCE"])
        cfg = yaml.safe_load((source / "configs/default_configs.yml").read_text())
        channels = 512 if qm9 else 256
        cfg.update(embedding_dimension=channels, num_edges_eachgroup=channels//32, cutoff=cutoff,
                   derivative=False, output_model={"mu":"DipoleMoment","r2":"ElectronicSpatialExtent"}.get(task,"Scalar"))
        self.net = create_model(cfg)
        self.net.representation_model.distance = Distance()

    def forward(self, b):
        from torch_geometric.data import Data
        self.net.representation_model.distance.graph = b.all_edges
        return self.net(Data(z=b.z, pos=b.pos, batch=b.group))[0].reshape(-1)


def build(name, cutoff, task, qm9, neighbors):
    if name == "freecg":
        return FreeCGModel(cutoff, task, qm9)
    if name == "mace":
        return MACEModel(cutoff, task, neighbors)
    if name == "painn":
        return PaiNNModel(cutoff, task)
    return AtomField(cutoff, task)
