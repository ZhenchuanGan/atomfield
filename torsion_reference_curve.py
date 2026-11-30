"""Train-only 3-term Fourier fit on the rigid scan; scores same angles as the GNN."""
import json
from pathlib import Path

import numpy as np

from torsion_train import split_at


def main():
    with np.load("data/torsion_scan.npz") as data:
        a = data["angle_deg"]
        energy = data["energy"]-data["energy"][np.flatnonzero(a==0)[0]]
        torque = (data["force"] * data["tangent"]).sum(axis=(1,2))
        pos = data["pos"]
    k = np.arange(1,4)
    phase = np.deg2rad(a[:, None]) * k
    e_basis = np.cos(phase)-1
    t_basis = np.sin(phase)*k
    parts = np.array([split_at(deg) for deg in a])
    tr = parts=="train"
    se = energy[tr].std()
    st = np.sqrt(np.mean(torque[tr]**2))
    x = np.concatenate([e_basis[tr]/se, t_basis[tr]/st])
    y = np.concatenate([energy[tr]/se,torque[tr]/st])
    coef=np.linalg.lstsq(x,y,rcond=None)[0]
    pred_e, pred_t = e_basis@coef,t_basis@coef
    scores = {s:dict(n=int((parts==s).sum()),
                     energy_mae_eV=float(abs(pred_e[parts==s]-energy[parts==s]).mean()),
                     torque_mae_eV_rad=float(abs(pred_t[parts==s]-torque[parts==s]).mean()))
              for s in ("train","val","test")}
    hh = np.linalg.norm(pos[:,0]-pos[:,-1],axis=1)
    report = dict(coefficients_eV=coef.tolist(), HH_range_A=[float(hh.min()),float(hh.max())],
                  split_sizes={s:int((parts==s).sum()) for s in ("train","val","test","guard")},
                  scores=scores)
    path=Path("results/torsion/fourier_reference.json")
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(path)


if __name__ == "__main__":
    main()
