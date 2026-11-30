"""Small-sample additive readouts of the same frozen 3 Å atomic fields."""
import sys, json, itertools
from pathlib import Path
import torch
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import svd
root=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(root))
from benchmark_md22_field_probe import fit_head
from fit_large_readout import scores

def design(x,dx,z,tr,kind):
 rows=[];forces=[]
 for element in np.unique(z):
  sel=z==element
  a=x[:,sel];g=dx[:,sel]
  train=a[tr].reshape(-1,a.shape[-1]);mean=train.mean(0)
  _,s,v=svd(train-mean,full_matrices=False)
  d=12
  w=v[:d].T/(s[:d]/np.sqrt(len(train)))
  q=(a-mean)@w
  dq=(g.swapaxes(-1,-2)@w)
  pairs=np.asarray(list(itertools.combinations_with_replacement(range(d),2))).T
  ii,jj=pairs
  def pool(y,grad): # per-center descriptor derivative to coordinate-force columns
   rows.append(y.sum(1));forces.append(-np.einsum('namd,nadk->nmk',dq,grad,optimize=True))
  eye=np.eye(d)
  pool(q,np.broadcast_to(eye,q.shape[:2]+eye.shape))
  p=q[:,:,ii]*q[:,:,jj]
  dp=eye[:,ii]*q[:,:,None,jj]+eye[:,jj]*q[:,:,None,ii]
  pool(p,dp)
  if kind=='cubic':
   ii,jj,kk=np.asarray(list(itertools.combinations_with_replacement(range(d),3))).T
   # use small feature blocks to bound peak RAM
   for i,j,k in zip(np.array_split(ii,8),np.array_split(jj,8),np.array_split(kk,8)):
    qi,qj,qk=q[:,:,i],q[:,:,j],q[:,:,k]
    grad=eye[:,i]*(qj*qk)[:,:,None,:]+eye[:,j]*(qi*qk)[:,:,None,:]+eye[:,k]*(qi*qj)[:,:,None,:]
    pool(qi*qj*qk,grad)
  if kind=='rbf':
   # kmeans++ style deterministic farthest-point centers in per-element field space
   train_q=q[tr].reshape(-1,d)
   centers=[np.argmin(np.linalg.norm(train_q,axis=1))]
   dist=np.full(len(train_q),np.inf)
   for _ in range(min(180,len(train_q))-1):
    dist=np.minimum(dist,np.sum((train_q-train_q[centers[-1]])**2,axis=1))
    centers.append(dist.argmax())
   c=train_q[centers]
   ds=cdist(c,c)
   h=np.median(np.sort(ds,axis=1)[:,4])
   for b in [h,2*h]:
    for part in np.array_split(c,4):
     dv=q[:,:,None,:]-part[None,None,:,:];K=np.exp(-.5*(dv*dv).sum(-1)/b**2)
     pool(K,(-dv*K[:,:,:,None]/b**2).swapaxes(-1,-2))
 return np.column_stack(rows),np.concatenate(forces,axis=-1)


def main():
    from reproduce import subset
    from freecg_study.aspirin_varpro import AspirinPanel, OUT_VARPRO, load_model
    from compare_md22_multiscale_probe import VARIANCES
    from md22_varpro_fit import _fixed_field, force_columns_by_coordinate
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    panel = AspirinPanel("cuda:0", load_test=False)
    subset(panel)
    checkpoint = OUT_VARPRO / "channels16/frozen/seed43/best.pt"
    model = load_model(torch.load(checkpoint, map_location=panel.device, weights_only=True), panel.device)
    values, derivatives = [], []
    with _fixed_field(model, True):
        for pos, graph in zip(panel.pos, panel.topology(model)):
            x = pos.detach().requires_grad_()
            h, *averages = model.atomic_channels(panel.z, x, graph, probe_variance=VARIANCES)
            h = h.double()
            local = torch.cat([h, *(v.double()-h for v in averages)], dim=-1)
            J = -force_columns_by_coordinate(local.flatten(), x)
            values.append(local.detach().cpu().numpy())
            derivatives.append(J.reshape(x.numel(), -1).T.reshape(*local.shape, x.numel()).cpu().numpy())
    for kind in ("cubic", "rbf"):
        v, g = design(np.stack(values), np.stack(derivatives), panel.z.cpu().numpy(),
                      panel.splits["train"], kind)
        g = g.reshape(*panel.force.shape, -1)
        head = fit_head(panel, v, g, v.shape[1])
        weights = np.asarray(head["weights"])
        energy, force = v @ weights + head["intercept"], g @ weights
        metrics = {s: dict(energy_mae_eV=float(np.abs(energy[ids]-panel.e[ids]).mean()),
                           force_mae_eV_A=float(np.abs(force[ids]-panel.force[ids]).mean()))
                   for s,ids in panel.splits.items()}
        print(kind, head["ridge"], json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
