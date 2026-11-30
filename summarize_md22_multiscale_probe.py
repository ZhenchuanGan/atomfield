"""Audit and summarize the matched seven-system multiscale experiment."""

import csv
from pathlib import Path
import json
from collections import Counter

import numpy as np

from summarize_md22_varpro import frame_interval

root=Path('results/md22_field_probe')
out=root/'multiscale'
data=Path('data/large_benchmark')
systems={
 "ala3_256":"短肽",
 "dha_256":"DHA",
 "atat_256":"AT–AT",
 "stachyose_256":"水苏糖",
 "atat_cgcg_256":"AT–AT–CG–CG",
 "buckyball_256":"富勒烯捕获体",
 "nanotube_256":"双壁碳纳米管",
}
counts=Counter()
pairs, summary=[],[]
arms=('single','multiscale','multiscale_mixed','selected','force_selected','mace')
for panel,name in systems.items():
 rows=[]
 frame_pairs=[]
 for seed in (43,44,45):
  folder=out/panel/f'seed{seed}'
  m=json.loads((folder/'metrics.json').read_text())
  selected=m['selected']
  force_selected=min(m['heads'],key=lambda a:m['heads'][a]['val']['force_mae_eV_A'])
  assert selected==min(m['heads'],key=lambda a:m['heads'][a]['val']['selection_score'])
  source=json.loads((root/panel/f'seed{seed}'/'metrics.json').read_text())
  assert m['checkpoint_sha256']==source['checkpoint_sha256']
  assert m['data_sha256']==source['data_sha256']
  row=dict(system=name,panel=panel,seed=seed,selected=selected,force_selected=force_selected)
  timing=json.loads((folder/'mace_timing.json').read_text())
  assert timing['selected']==selected
  for key,value in timing['latency'].items():
   assert value['n']==36
   row[key+'_matched_latency_ms']=value['p50_ms']
  with np.load(data/f'{panel}.npz') as d, np.load(folder/'test_predictions.npz') as p:
   test=d['test_idx']
   np.testing.assert_array_equal(p['frame_idx'],d['frame_idx'][test])
   for arm,h in m['heads'].items():
    force=p[arm+'_force_eV_A']
    e=p[arm+'_centered_energy_eV']+p['reference_eV']
    scores={'force_mae_eV_A':float(np.abs(force-d['force'][test]).mean()),
            'energy_mae_eV':float(np.abs(e-d['energy'][test]).mean())}
    for key,value in scores.items():
     np.testing.assert_allclose(value,h['test'][key],rtol=1e-8,atol=1e-10)
     row[arm+'_'+key]=value
     if arm==selected:row['selected_'+key]=value
     if arm==force_selected:row['force_selected_'+key]=value
   with np.load(Path('results/mace_comparison')/panel/f'seed{seed}'/'test_predictions.npz') as baseline:
    np.testing.assert_array_equal(baseline['frame_idx'],p['frame_idx'])
    delta=np.abs(p[selected+'_force_eV_A']-d['force'][test])-np.abs(baseline['force_eV_A']-d['force'][test])
    frame_pairs.append(delta.mean((1,2)))
  for arm in ('single','selected'):
   assert m['latency'][arm]['n']==36
   row[arm+'_latency_ms']=m['latency'][arm]['p50_ms']
  record=json.loads((Path('results/mace_comparison')/panel/f'seed{seed}'/'metrics.json').read_text())
  assert record['data_sha256']==m['data_sha256']
  for key in ('force_mae_eV_A','energy_mae_eV'):
   row['mace_'+key]=record['test'][key]
  counts[selected]+=1
  rows.append(row)
 pairs.extend(rows)
 result=dict(system=name)
 for arm in arms:
  for metric in ['force_mae_eV_A','energy_mae_eV']:
   key=arm+'_'+metric
   result[key]=float(np.mean([r[key] for r in rows]))
 for arm in ('single','selected'):
  key=arm+'_latency_ms'
  result[key]=float(np.median([r[key] for r in rows]))
 for arm in ('atomfield','mace'):
  key=arm+'_matched_latency_ms'
  result[key]=float(np.median([r[key] for r in rows]))
 result['force_delta_ci_low_eV_A'], result['force_delta_ci_high_eV_A']=frame_interval(frame_pairs)
 result['atomfield_force_wins']=sum(r['selected_force_mae_eV_A']<r['mace_force_mae_eV_A'] for r in rows)
 result['matched_latency_ratio']=float(np.median([r['atomfield_matched_latency_ms']/r['mace_matched_latency_ms'] for r in rows]))
 summary.append(result)

for filename,rows in (('summary.csv',summary),('paired.csv',pairs)):
 with (out/filename).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0].keys())
  writer.writeheader()
  writer.writerows(rows)
(out/'summary.json').write_text(json.dumps(dict(systems=summary,selected_heads=counts),indent=2)+'\n')
for r in summary:
 print(r['system'],*[round(r[m+'_force_mae_eV_A'],5) for m in arms],
       [round(r[m+'_energy_mae_eV'],5) for m in arms],
       [round(r[m+'_latency_ms'],3) for m in ('single','selected')])
print(counts)
