"""Export FP64 center/probe features and their negative Cartesian Jacobians.

For a shared-width two-layer field, a first-layer center is an input atom or
the midpoint of two input atoms. Its channel amplitudes factor into one
geometry-dependent scalar and an element/message template. The second-layer
linear channel mixing can therefore be applied to these templates once. Terms
that share a center and variance can then be added before squaring the field.

The default output preserves each atom, with columns ordered (atom, probe,
channel). With --linear-only, contributions are summed by element, yielding
(element, probe, channel) columns. Both outputs follow the fitted model's
feature normalization and exclude its final energy scale and readout weights.
"""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    # Each worker gets its own physical core for the small per-atom dense products.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import torch

from .aspirin_scaled_model import ScaledAtomField
from .train import Data, atomic_json


class FrozenInputs:
    """Factor channel constants out of the first-layer residual, linear and square amplitudes."""
    def __init__(self, model, species, channels):
        z = self.z = np.asarray(species)
        n = len(z)
        self.eye = np.eye(n)
        self.p, self.q = p, q = np.triu_indices(n)
        self.basis_centers = np.concatenate((self.eye,self.eye,(self.eye[p]+self.eye[q])*.5))
        layer1, layer2 = model.field.layers
        embed = model.field.embedding.weight
        E = len(embed)
        H = torch.cat((layer1.self_mix(embed),layer1.neighbor_mix(embed)))
        product = (H[:,None,:]*H[None,:,:]*layer1.gamma).flatten(0,1)
        templates = torch.cat((embed,H,product),dim=0)
        self.raw = templates[:,channels].detach().numpy()
        self.own = layer2.self_mix(templates)[:,channels].detach().numpy()
        self.other = layer2.neighbor_mix(templates)[:,channels].detach().numpy()
        self.gamma = layer2.gamma[channels].detach().numpy()
        linear = np.broadcast_to(z,(n,n))+(1-self.eye.astype(int))*E
        self.tags = np.concatenate((np.broadcast_to(z,(n,n)),E+linear,3*E+2*E*linear[:,p]+linear[:,q]),axis=1)
        self.sigma2 = model.field.sigma**2
        self.t1,self.t2 = [float((2*l.log_tau).exp()) for l in (layer1,layer2)]
        self.probes = np.array([0.,.25**2,.5**2,.85**2])
        self.cutoff = model.field.cutoff
        self.mean = model.feature_mean[z][:,:,channels].detach().numpy()
        self.std = model.feature_std[z][:,:,channels].detach().numpy()

    def geometry(self, xyz):
        n, s, t = len(xyz),self.sigma2,self.t1
        p,q = self.p,self.q
        r = xyz[:,None,:]-xyz[None,:,:]
        dist = np.linalg.norm(r,axis=-1)
        near = dist < self.cutoff
        u = np.where(near,.5*(1+np.cos((np.pi/self.cutoff)*dist)),0.)
        # np.sinc uses sin(pi*x)/(pi*x), including its finite value at zero.
        slope = np.where(near,-.5*(np.pi/self.cutoff)**2*np.sinc(dist/self.cutoff),0.)
        difference = self.eye[:,None,:]-self.eye[None,:,:]
        du = ((r*slope[:,:,None])[:,:,None,:]*difference[:,:,:,None]).reshape(n,n,3*n)
        linear_scale = (s/(s+t))**1.5
        pair_scale = ((s/(s+2*t))**1.5 * (1+(p!=q).astype(float)) *
                      np.exp((r[p,q]**2).sum(1)/(-4*s)))
        dpair = (difference[p,q,:,None]*((-.5/s)*pair_scale[:,None]*r[p,q])[:,None,:]).reshape(len(p),3*n)
        product = u[:,p]*u[:,q]
        scalar = np.concatenate((self.eye,u*linear_scale,product*pair_scale),axis=1)
        dscalar = np.concatenate((np.zeros_like(du),du*linear_scale,
                     (du[:,p]*u[:,q,None]+du[:,q]*u[:,p,None])*pair_scale[None,:,None]
                        +product[:,:,None]*dpair[None]),axis=1)
        return u,du,scalar,dscalar

    def __call__(self, xyz, *, linear_only=False):
        xyz = np.asarray(xyz,dtype=np.float64)
        n,c = len(xyz),len(self.gamma)
        u,du,scalar,dscalar = self.geometry(xyz)
        mu = self.basis_centers @ xyz
        variance = np.repeat([self.sigma2,self.sigma2+self.t1,self.sigma2*.5+self.t1],[n,n,len(self.p)])
        own = scalar[:,:,None]*self.own[self.tags]
        neighbor = scalar[:,:,None]*self.other[self.tags]
        msg = own + ((u-self.eye) @ neighbor.reshape(n,-1)).reshape(own.shape)
        if linear_only:
            _, first_atom, counts = np.unique(self.z,return_index=True,return_counts=True)
            row_ids = self.z
            n_rows = len(first_atom)
            mean, std = counts[:,None,None]*self.mean[first_atom], self.std[first_atom]
        else:
            row_ids = np.arange(n)
            n_rows = n
            mean, std = self.mean, self.std
        vals = np.zeros((n_rows,4,c)); grads = np.zeros((n_rows,4,n,3,c))
        for i in range(n):
            first = np.flatnonzero(scalar[i])
            vf = variance[first]
            xf = mu[first]-xyz[i]
            xf2 = (xf*xf).sum(1)
            wf = self.basis_centers[first]-self.eye[i]
            first_channels = self.raw[self.tags[i,first]]
            # All active first-layer terms from receivers that message this recipient.
            j,k = np.nonzero((u[i,:,None]!=0) & (scalar!=0))
            basis,inv = np.unique(k,return_inverse=True)
            v = variance[basis]
            x = mu[basis]-xyz[i]; r2=(x*x).sum(1)
            wb = self.basis_centers[basis]-self.eye[i]
            dx2 = ((x[:,None,:]-x[None,:,:])**2).sum(2)
            vv = v[:,None]*v
            sum_v = v[:,None]+v
            a = msg[i,basis]
            xa = (x[:,:,None]*a[:,None,:]).reshape(len(basis),-1)
            second_channels = np.where((i==j)[:,None],self.own[self.tags[j,k]],self.other[self.tags[j,k]])
            dm = u[i,j,None]*dscalar[j,k] + scalar[j,k,None]*du[i,j]
            for s,broad in enumerate(self.probes):
                t = self.t2+broad
                rf = (vf/(vf+broad))**1.5*np.exp(-.5*xf2/(vf+broad))
                residual = rf*scalar[i,first]
                linear = (v/(v+t))**1.5*np.exp(-.5*r2/(v+t))
                denom = vv + t*sum_v
                kernel = (vv/denom)**1.5*np.exp(-.5*(r2[:,None]*v + v[:,None]*r2 + t*dx2)/denom)
                ka = kernel @ a
                vals[row_ids[i],s] += residual @ first_channels + linear @ a + self.gamma*(a*ka).sum(0)
                # First-layer residual amplitude and center pullbacks.
                gradient = dscalar[i,first].T @ (rf[:,None]*first_channels)
                dcenter = -xf[:,:,None]*(residual/(vf+broad))[:,None,None]*first_channels[:,None,:]
                gradient += (wf.T @ dcenter.reshape(len(first),3*c)).reshape(n*3,c)
                # Second-layer message amplitude pullback.
                sensitivity = linear[:,None]+(2*self.gamma)*ka
                gradient += dm.T @ (second_channels*sensitivity[inv])
                # Gaussian-center derivatives, including both entries of each ordered pair.
                kd = kernel/denom
                weighted = kd @ ((v+t)[:,None]*a)
                nearby = (kd @ xa).reshape(len(basis),3,c)
                dc = (-2*self.gamma)*a[:,None,:]*(x[:,:,None]*weighted[:,None,:]-t*nearby)
                dc -= x[:,:,None]*(linear/(v+t))[:,None,None]*a[:,None,:]
                gradient += (wb.T @ dc.reshape(len(basis),3*c)).reshape(n*3,c)
                grads[row_ids[i],s] += gradient.reshape(n,3,c)
        vals[:,1:] -= vals[:,:1]
        grads[:,1:] -= grads[:,:1]
        vals = (vals-mean)/std
        columns = (-grads/std[:,:,None,None,:]).transpose(2,3,0,1,4)
        if linear_only:
            return vals.ravel(),columns.reshape(n,3,-1)
        return vals,columns


def check(model,z,xyz,engine,indices,linear_only):
    """Compare values and three dense eager force contractions on a real geometry."""
    pos=torch.tensor(xyz[None],dtype=torch.float64,requires_grad=True)
    zz=torch.from_numpy(z)
    raw=model._readout_inputs(zz,pos)[0]
    normalized=((raw-model.feature_mean[zz])/model.feature_std[zz])[:,:,indices]
    if linear_only:
        normalized=normalized.new_zeros((len(model.coeff),*normalized.shape[1:])).index_add(0,zz,normalized).flatten()
    h,j=engine(xyz,linear_only=linear_only)
    errors = dict(max_feature_abs_difference=float(np.max(np.abs(h-normalized.detach().numpy()))))
    np.testing.assert_allclose(h,normalized.detach().numpy(),atol=2e-9,rtol=2e-9)
    discrepancies=[]
    rng=np.random.default_rng(428)
    for i in range(3):
        w=rng.normal(size=h.shape)/np.sqrt(h.size)
        f,=torch.autograd.grad(-(normalized*torch.from_numpy(w)).sum(),pos,retain_graph=i<2)
        inferred=j.reshape(j.shape[0],3,-1) @ w.ravel()
        discrepancies.append(float(np.max(np.abs(f.detach().numpy()[0]-inferred))))
        np.testing.assert_allclose(inferred,f.detach().numpy()[0],atol=2e-8,rtol=2e-8)
    errors["max_force_contraction_abs_difference"]=max(discrepancies)
    return errors


def write_row(i):
    h,dh=ENGINE(POSITIONS[i],linear_only=POOLED)
    H[i]=h
    DH[i]=dh
    return i


def extract(checkpoint, folder, workers, channels, linear_only):
    global H,DH,ENGINE,POSITIONS,POOLED
    with checkpoint.open("rb") as f:
        sha=hashlib.sha256(f.read()).hexdigest();f.seek(0)
        state=torch.load(f,map_location="cpu",weights_only=True)
    cfg=state["config"]
    data=Data("rMD17","aspirin")
    if data.sha!=cfg["source_sha256"]:
        raise ValueError("Data differs from the locked fit")
    ids=np.array(cfg["train_rows"]+cfg["val_rows"])
    np.testing.assert_array_equal(ids,np.r_[data.train,data.val])
    split_hash=hashlib.sha256(np.r_[data.train,data.val,data.test].astype("<i8").tobytes()).hexdigest()
    if split_hash != cfg["split_sha256"]:
        raise ValueError("Split differs from the locked fit")
    kinds,z=np.unique(data.z,return_inverse=True)
    np.testing.assert_array_equal(kinds,cfg["elements"])
    indices=torch.linspace(0,cfg["channels"]-1,channels).round().long().numpy()
    if len(set(indices))!=channels:
        raise ValueError("Selected duplicate channels")
    settings=dict(checkpoint_sha256=sha,source_sha256=data.sha,split_sha256=cfg["split_sha256"],
              epoch=state["epoch"],channels=indices.tolist(),train_rows=len(cfg["train_rows"]),
              val_rows=len(cfg["val_rows"]),dtype="float64",derivative="dh[frame, coordinate_atom, xyz, feature_atom, probe, channel] = -d(h)/d(position)")
    POOLED=linear_only
    if linear_only:
        settings.update(pooled_columns="flatten [element, probe, selected-channel]; no energy scaling",
                        derivative="dh[frame, coordinate_atom, xyz, pooled_column] = -d(h)/d(position)")
    final=folder/"manifest.json"
    if final.exists():
        result=json.loads(final.read_text())
        if result["settings"]!=settings:
            raise ValueError("Different settings for existing field archive")
        return
    model=ScaledAtomField(len(kinds),cfg["channels"],cfg["cutoff_A"]).double().requires_grad_(False)
    model.load_state_dict(state["weights"])
    model.eval()
    ENGINE=FrozenInputs(model,z,indices)
    POSITIONS=data.pos[ids].astype(np.float64)
    start=perf_counter()
    proof=check(model,z,POSITIONS[0],ENGINE,indices,linear_only)
    print(f"Reference checks: {proof}; {perf_counter()-start:.2f} s",flush=True)
    np.save(folder/"channels.npy",indices)
    np.save(folder/"ids.npy",ids)
    columns=(len(kinds)*4*channels,) if linear_only else (len(z),4,channels)
    H=np.lib.format.open_memmap(folder/"h.npy",mode="w+",dtype="float64",shape=(len(ids),*columns))
    DH=np.lib.format.open_memmap(folder/"dh.npy",mode="w+",dtype="float64",shape=(len(ids),len(z),3,*columns))
    with mp.get_context("fork").Pool(workers) as pool:
        for count,_ in enumerate(pool.imap_unordered(write_row,range(len(ids))),1):
            if count==1 or count%50==0:
                print(f"Extracted {count}/{len(ids)} in {perf_counter()-start:.2f} s",flush=True)
    H.flush();DH.flush()
    atomic_json(final,dict(settings=settings,reference_check=proof,workers=workers,elapsed_s=perf_counter()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--channels",type=int,default=32)
    parser.add_argument("--linear-only",action="store_true",help="Pool by element and write linear center/probe columns only.")
    args=parser.parse_args()
    if min(args.workers,args.channels)<1:
        parser.error("Positive worker and channel counts required")
    args.folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    with (args.folder/"job.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        extract(args.checkpoint,args.folder,args.workers,args.channels,args.linear_only)
