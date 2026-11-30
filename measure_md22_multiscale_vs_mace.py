"""Interleave end-to-end single-frame force calls from frozen AtomField and MACE."""

import argparse
import json
import os
from time import perf_counter

import numpy as np
import torch
from benchmark_large_training import CUTOFF, file_sha, save_json
from benchmark_md22_field_probe import OUT
from benchmark_md22_varpro import OUT as FIELD, Panel
from compare_mace import OUT as MACE
from compare_md22_multiscale_probe import PANELS, feature_row
from compare_md22_probe_width import read_previous
from export_large_quadratic import load_model
from extract_large_readout import radius_edges
from mace_baseline import MaceEnergy

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--panels',choices=PANELS,nargs='+',required=True)
 parser.add_argument('--device',default='cuda:0')
 a=parser.parse_args()
 os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
 torch.set_num_threads(1)
 torch.cuda.set_device(a.device)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.use_deterministic_algorithms(True)
 for panel in a.panels:
  d=Panel(panel,a.device)
  indices=d.splits['test']
  selected=np.linspace(0,len(indices)-1,12,dtype=int)
  graph=[radius_edges(d.xyz[i], CUTOFF, a.device) for i in indices]
  for seed in (43,44,45):
   af=FIELD/panel/f'seed{seed}'/'best.pt'
   folder=OUT/'multiscale'/panel/f'seed{seed}'
   m=json.loads((folder/'metrics.json').read_text())
   ref=read_previous(d,panel,seed,file_sha(af))
   center=torch.as_tensor(ref['train_center'],device=a.device,dtype=torch.float64)
   ck=torch.load(af, map_location=a.device,weights_only=True)
   field=load_model(ck,a.device)
   plans=d.topology(field)
   store=MACE/panel/f'seed{seed}'
   trained=json.loads((store/'metrics.json').read_text())
   mace=MaceEnergy(d.elements,d.z,trained['avg_train_neighbors'],CUTOFF).to(a.device)
   mace.load_state_dict(torch.load(store/'best.pt',map_location=a.device,weights_only=True)['state_dict'])
   mace.eval().requires_grad_(False)
   head=m['selected']
   coef=torch.as_tensor(m['heads'][head]['weights'],device=a.device,dtype=torch.float64)
   bias=m['heads'][head]['intercept']
   names=('atomfield','mace')
   def evaluate(j,kind):
    i=indices[j]
    p=torch.as_tensor(d.xyz[i],device=a.device,dtype=torch.float32).requires_grad_()
    if kind=='atomfield':
     e=feature_row(field,d,p,plans[i],center,head)@coef+bias
    else:
     e=mace(p[None],[graph[j]])[0]
    f,=torch.autograd.grad(e,p)
    return e.detach().item(), -f.detach().cpu().numpy()
   with np.load(store/'test_predictions.npz') as old, np.load(folder/'test_predictions.npz') as new:
    np.testing.assert_array_equal(old['frame_idx'], new['frame_idx'])
    for j in selected[:3]:
     for k in names:
      e,f=evaluate(j,k)
      e_ref,f_ref=(old['energy_eV'][j]-d.reference,old['force_eV_A'][j]) if k=='mace' else (new[head+'_centered_energy_eV'][j],new[head+'_force_eV_A'][j])
      np.testing.assert_allclose(e,e_ref,atol=.007,rtol=.002)
      np.testing.assert_allclose(f,f_ref,atol=.008,rtol=.003)
   durations={k:[] for k in names}
   for trial,j in enumerate(np.tile(selected,3)):
    for k in (names if trial%2==0 else names[::-1]):
     start=perf_counter()
     evaluate(j,k)
     torch.cuda.synchronize(a.device)
     durations[k].append(1000*(perf_counter()-start))
   stats={k:dict(p50_ms=float(np.median(v)),n=len(v)) for k,v in durations.items()}
   save_json(folder/'mace_timing.json',dict(scope='single geometry host-to-host, interleaved with identical frames and resident graph',
             device=a.device,checkpoint_sha256=file_sha(af),mace_sha256=trained['checkpoint_sha256'],selected=head,latency=stats))
   print(panel,seed,head,stats,flush=True)

if __name__=='__main__':
 main()
