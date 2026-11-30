"""Count exact nonzero-support bases and all last-layer ordered pairs on MD frames."""
from pathlib import Path
import json

import numpy as np


def counts(pos, widths, cutoff):
    delta = pos[:, None, :] - pos[None, :, :]
    closed = np.einsum("ijk,ijk->ij",delta,delta)<cutoff**2
    n = len(pos)
    # A pair of distinct initial source atoms p,q contributes at query i precisely
    # if at least one sender j in the closed neighborhood of i can see both p,q.
    sizes = []
    for i in range(n):
        local = closed[closed[i]]
        local = local[:,local.any(0)].astype(np.int16)
        two_hop = local.shape[1]
        atom_pairs = (np.count_nonzero(local.T @ local)-two_hop)//2
        k = (widths * int(closed[i].sum())     # H1 residual source at each sender
             + widths * two_hop                 # H1 linear term per two-hop source
             + (widths*(widths+1)//2) * two_hop # same atom, all pairs of widths
             + widths**2 * atom_pairs)          # distinct atoms, all pairs of widths
        sizes.append(k)
    q = np.asarray(sizes,dtype=np.int64)
    return dict(n_atoms=n, directed_edges=int(closed.sum()-n),
                min_local_basis_count=int(q.min()), max_local_basis_count=int(q.max()),
                total_local_basis_count=int(q.sum()), ordered_pairs=int(np.dot(q,q)))


def main():
    datasets=("aspirin","ala3","stachyose","nanotube")
    result={}
    for name in datasets:
        with np.load(Path('data/large_benchmark')/(name+'.npz')) as d:
            frames=d['pos'].astype(np.float64)
            ids=d['frame_idx'].tolist()
        entries={}
        for u in (1,4):
            rows=[dict(frame=idx,**counts(pos,u,3.)) for pos,idx in zip(frames,ids)]
            n=rows[0]['n_atoms']
            dense_basis=2*n*u+(n*u)*(n*u+1)//2
            entries[str(u)]=dict(first=rows[0],min_pairs=min(r['ordered_pairs'] for r in rows),
                                 mean_pairs=float(np.mean([r['ordered_pairs'] for r in rows])),
                                 max_pairs=max(r['ordered_pairs'] for r in rows),
                                 dense_global_ordered_pairs=n*dense_basis**2,
                                 frames=rows)
        result[name]=entries
    output=Path('results/large_benchmark/field_pair_counts.json')
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    for key,rows in result.items():
        print(key,*[(u,round(r['mean_pairs']/1e6,2),r['first']['ordered_pairs']) for u,r in rows.items()])


if __name__=='__main__':
    main()
