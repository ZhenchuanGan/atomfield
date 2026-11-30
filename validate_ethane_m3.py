"""Verify the central-edge representation, with Cartesian gradients in FP64."""
import numpy as np
import torch

from benchmark_ethane_m3 import OUT, MODELS, Potential, model_for, save_json
from benchmark_torsion_depth import Surface
from ethane_m3 import methyl_m3
from torsion_depth_field import ProjectedField


def evaluate(model, pos):
    return tuple(x.detach() for x in model.energy_force(pos))


def main():
    torch.set_num_threads(1)
    with np.load(OUT/"barriers.npz") as data:
        shape=data["curve_id"]=="angle_0"
        angles=data["angle_deg"][shape]
        pos=torch.from_numpy(data["pos"][shape])
        z=torch.tensor(np.unique(data["z"],return_inverse=True)[1]) if "z" in data else torch.tensor([1,0,0,0,1,0,0,0])
        rigid=data["curve_id"]=="rigid_0"
        phases=np.deg2rad(data["angle_deg"][rigid])
        pairs=methyl_m3(torch.from_numpy(data["pos"][rigid]))
        overlap=(pairs[:,0]*pairs[:,1]).sum(-1).numpy()
        np.testing.assert_allclose(overlap/overlap[0],np.cos(3*phases),atol=1.e-13)
    raw=Surface("cpu","bond","ethane")
    torch.manual_seed(43)
    field=ProjectedField(3,False,raw.neighbors,share_after_first=True,basis_neighbors=raw.basis_neighbors)
    legacy=Potential(field,z).double().requires_grad_(False)
    results={}
    torch.manual_seed(703)
    weights=torch.randn(28,dtype=torch.float64)
    legacy.w.copy_(weights)
    ref_e,ref_f=evaluate(legacy,pos[:1])
    rotation=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))[0]
    perm=[4,6,7,5,0,3,1,2]
    triple=pos[np.isin(angles,[0.,120.,240.])]
    for kind in MODELS:
        torch.manual_seed(43)
        model=Potential(model_for(kind),z).double().requires_grad_(False)
        model.w.copy_(weights)
        e,f=evaluate(model,pos[:1])
        other_e,other_f=evaluate(model,-pos[:1,perm]@rotation+.45)
        e_gap=float((e-other_e).abs().max())
        f_gap=float((f[:,perm]@rotation+other_f).abs().max())
        assert max(e_gap,f_gap)<1.e-8
        twist=model(triple).detach().numpy()
        spread=float(np.ptp(twist))
        if kind=="abb":
            torch.testing.assert_close(e,ref_e,rtol=1.e-10,atol=1.e-10)
            torch.testing.assert_close(f,ref_f,rtol=1.e-10,atol=1.e-10)
            assert spread>1.e-8
        else:
            assert spread<1.e-9
        results[kind]=dict(rigid_transform_energy=e_gap,rigid_transform_force=f_gap,three_sector_energy_spread=spread)
    save_json(OUT/"symmetry_replay.json",results)
    print(results)


if __name__=="__main__":
    main()
