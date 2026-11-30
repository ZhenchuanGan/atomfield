"""Paired depth pilot on H2O2, holding out entire O–O bond lengths."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from benchmark_large_training import file_sha, save_json
from torsion_depth_field import ProjectedField
from torsion_train import score


OUT = Path(__file__).resolve().parent/"results/torsion_depth"
ETHANE_OUT = OUT.parent/"ethane_torsion"
ROLES = {"train": (1.46,1.475), "val": (1.49,), "test": (1.45,1.50)}
ETHANE_ROLES = {"train": (1.515,1.53), "val": (1.545,), "test": (1.505,1.555)}
CONFIGS = (("full",2),("full",3),("full",4),("spherical",2),("spherical",3),
           ("spherical",4),("painn",2),("painn",4),("exact",2))
TIED_CONFIGS = (("tied",2),("tied",3),("tied",4))
PARTIAL_CONFIGS = (("partial",2),("partial",3),("partial",4))


class Surface:
    def __init__(self, device, graph, molecule="h2o2"):
        self.molecule = molecule
        self.root = ETHANE_OUT if molecule=="ethane" else OUT
        self.roles = ETHANE_ROLES if molecule=="ethane" else ROLES
        path = self.root/"surface.npz"
        self.sha = file_sha(path)
        with np.load(path) as archive:
            self.length, self.angle = archive["length_A"], archive["angle_deg"]
            species, kinds = np.unique(archive["z"],return_inverse=True)
            self.species = species.tolist()
            self.z = torch.as_tensor(kinds,device=device)
            self.anchor = int(np.flatnonzero((self.length==self.roles["train"][-1])&(self.angle==0))[0])
            for name in ("pos","force","tangent"):
                setattr(self,name,torch.tensor(archive[name],device=device,dtype=torch.float64))
            self.energy = torch.tensor(archive["energy"]-archive["energy"][self.anchor],device=device)
        self.torque = (self.tangent*self.force).sum((1,2))
        indices = torch.arange(len(self.z),device=device)
        distance = (indices[:,None]-indices[None,:]).abs()
        bonds = distance == 1
        self.stretch_start = 2
        if molecule == "ethane":
            self.stretch_start = 4
            bonds = torch.zeros_like(bonds)
            senders = [0,0,0,0,4,4,4]
            receivers = [1,2,3,4,5,6,7]
            bonds[senders,receivers] = bonds[receivers,senders] = True
            # The compact projection supports can be recovered from coordinates
            # on the entire rigid scan, including for radius-graph messages.
            nearby = (torch.cdist(self.pos,self.pos)<1.65) & (distance>0)
            if not torch.equal(nearby,bonds.expand_as(nearby)):
                raise ValueError("Ethane projection support must agree with the 1.65 Å coordinate graph")
        if graph == "bond":
            self.edge_mask = bonds
        else:
            if molecule=="h2o2" and not (torch.cdist(self.pos,self.pos)<3.).all():
                raise ValueError("Radius graph changed across scan")
            # Pass candidate edges; each model applies its smooth 3 Å cutoff per frame.
            self.edge_mask = distance > 0
        self.edges = self.edge_mask.nonzero()
        self.neighbors = self.pad_neighbors(self.edge_mask)
        self.basis_neighbors = self.pad_neighbors(bonds) if molecule=="ethane" else None
        self.ids = {key:np.flatnonzero(np.isin(self.length,lengths)) for key,lengths in self.roles.items()}
        tr = self.ids["train"]
        self.E_scale = self.energy[tr].std(unbiased=False).item()
        self.F_scale = self.force[tr].square().mean().sqrt().item()
        self.T_scale = self.torque[tr].square().mean().sqrt().item()

    @staticmethod
    def pad_neighbors(edge_mask):
        neighbors = [[i,*torch.where(row)[0].tolist()] for i,row in enumerate(edge_mask)]
        width = max(map(len,neighbors))
        return [row+[row[0]]*(width-len(row)) for row in neighbors]


class ExactTwo(torch.nn.Module):
    def __init__(self,surface):
        super().__init__()
        from atom_field import AtomFieldPotential

        self.model = AtomFieldPotential(2)
        self.head = torch.nn.Parameter(torch.empty(2,4))
        torch.nn.init.xavier_uniform_(self.head)
        self.model.readout.requires_grad_(False)
        self.model.element_bias.requires_grad_(False)
        self.mask = surface.edge_mask

    def forward(self,pos,z,edges):
        from torsion_energy import torsion_center_channels

        h = torsion_center_channels(self.model,z,pos,"full",edge_mask=self.mask)
        return (h*self.head[z]).sum((1,2))


def predict(model, surface, ids, train):
    pos = surface.pos[np.r_[ids,surface.anchor]].detach().requires_grad_()
    energy = model(pos,surface.z,surface.edges)
    force, = torch.autograd.grad(-energy.sum(),pos,create_graph=train)
    return energy[:-1]-energy[-1],force[:-1],(force[:-1]*surface.tangent[ids]).sum((1,2))


def evaluate(model,surface,ids,batch):
    examples = [predict(model,surface,ids[i:i+batch],False) for i in range(0,len(ids),batch)]
    return [torch.cat([row[j].detach() for row in examples]).cpu().numpy() for j in range(3)]


def pooled_metrics(surface,ids,values):
    metrics = score(surface,ids,values)
    for length in np.unique(surface.length[ids]):
        rows = np.flatnonzero(surface.length[ids]==length)
        where = {a:i for i,a in enumerate(surface.angle[ids][rows])}
        e,f,t = (value[rows] for value in values)
        energy = surface.energy[ids[rows]].cpu().numpy()
        reference_torque = surface.torque[ids[rows]].cpu().numpy()
        stats = score(surface,ids[rows],(e,f,t))
        stats.update(min_angle_deg=float(surface.angle[ids[rows]][e.argmin()]),
                     target_min_angle_deg=float(surface.angle[ids[rows]][energy.argmin()]))
        if surface.molecule == "ethane":
            stats.update(barrier_meV=float(1000*(e[where[0]]-e[where[60]])),
                         target_barrier_meV=float(1000*(energy[where[0]]-energy[where[60]])),
                         periodicity_error_meV=float(1000*abs(e[where[120]]-e[where[0]])))
        else:
            stats.update(trans_minus_128_meV=float(1e3*(e[where[180]]-e[where[128]])),
                         target_trans_minus_128_meV=float(1e3*(energy[where[180]]-energy[where[128]])),
                         torque_136_eV_rad=float(t[where[136]]),
                         target_torque_136_eV_rad=float(reference_torque[where[136]]))
        stats["torsion_relative_energy_mae_eV"] = float(np.abs(e-e[0]-energy+energy[0]).mean())
        metrics[str(length)] = stats
    return metrics


def train(args,folder):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    surface = Surface(args.device,args.graph,args.molecule)
    if args.model == "painn":
        from painn_torsion import BondPaiNN
        model = BondPaiNN(surface.species,args.depth)
    elif args.model == "exact":
        model = ExactTwo(surface)
    else:
        model = ProjectedField(args.depth,args.model=="spherical",surface.neighbors,
                               share_layers=args.model=="tied",share_after_first=args.model=="partial",
                               basis_neighbors=surface.basis_neighbors)
    model = model.to(device=args.device,dtype=torch.float64)
    init_sha = state_digest(model)
    optimizer = torch.optim.Adam(model.parameters(),lr=.003)
    history = []
    order_sha = hashlib.sha256()
    best = float("inf")
    tr,va,te = [surface.ids[k] for k in ("train","val","test")]
    for step in range(args.epochs+1):
        if step:
            order = rng.permutation(tr)
            order_sha.update(order.astype("<i8").tobytes())
            for start in range(0,len(order),args.batch):
                ids = order[start:start+args.batch]
                e,f,t = predict(model,surface,ids,True)
                loss = (((e-surface.energy[ids])/surface.E_scale).square().mean()
                        + ((f-surface.force[ids])/surface.F_scale).square().mean()
                        + ((t-surface.torque[ids])/surface.T_scale).square().mean())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        val = score(surface,va,evaluate(model,surface,va,args.batch))
        criterion = val["selection_score"]
        if not np.isfinite(criterion):
            raise ArithmeticError(f"Nonfinite validation score after epoch {step}")
        history.append(dict(epoch=step,**val))
        if criterion < best:
            best,best_epoch = criterion,step
            torch.save(model.state_dict(),folder/"best.pt")
        if step%20 == 0:
            print(step,val,flush=True)
    model.load_state_dict(torch.load(folder/"best.pt",map_location=args.device,weights_only=True))
    scores = {}
    for role,ids in surface.ids.items():
        values = evaluate(model,surface,ids,args.batch)
        scores[role] = pooled_metrics(surface,ids,values)
        if role == "test":
            np.savez_compressed(folder/"test_predictions.npz",ids=te,energy=values[0],force=values[1],torque=values[2])
    np.testing.assert_allclose(best,scores["val"]["selection_score"],atol=1e-7)
    if args.graph=="bond" and args.model=="spherical":
        assert max(abs(values[2])) < 1.e-8
    save_json(folder/"metrics.json",dict(model=args.model,depth=args.depth,seed=args.seed,graph=args.graph,
              parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),epochs=args.epochs,
              batch=args.batch,best_epoch=best_epoch,history=history,splits=surface.roles,scores=scores,
              data_sha256=surface.sha,checkpoint_sha256=file_sha(folder/"best.pt"),device=args.device,
              initial_state_sha256=init_sha,batch_order_sha256=order_sha.hexdigest()))
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)


def state_digest(model):
    digest = hashlib.sha256()
    for key,value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("full","spherical","painn","exact","tied","partial"),required=True)
    parser.add_argument("--depth",choices=(2,3,4),type=int,required=True)
    parser.add_argument("--seed",choices=(43,44,45),type=int,required=True)
    parser.add_argument("--graph",choices=("bond","radius"),default="bond")
    parser.add_argument("--molecule",choices=("h2o2","ethane"),default="h2o2")
    parser.add_argument("--epochs",type=int,default=120)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--worker",action="store_true")
    args = parser.parse_args()
    if args.molecule == "ethane":
        allowed = (("partial",3),("painn",2),("painn",3))
    else:
        allowed = (*CONFIGS,*TIED_CONFIGS,*PARTIAL_CONFIGS)
    if (args.model,args.depth) not in allowed:
        parser.error("This depth is not part of the selected model's comparison")
    root = ETHANE_OUT if args.molecule=="ethane" else OUT
    folder=root/args.graph/f"{args.model}{args.depth}"/f"seed{args.seed}"
    folder.mkdir(exist_ok=True,parents=True)
    if args.worker:
        train(args,folder)
        return
    if (folder/"timing.json").exists():
        raise FileExistsError(folder/"timing.json")
    start = perf_counter()
    with (folder/"run.log").open("w") as log:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],
                       env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    seconds = perf_counter()-start
    save_json(folder/"timing.json",dict(wall_seconds=seconds,scope="Whole process including data load, training, selection, checkpoint, test prediction and exit"))
    print(args.graph,args.model,args.depth,args.seed,round(seconds,2),flush=True)


if __name__ == "__main__":
    main()
