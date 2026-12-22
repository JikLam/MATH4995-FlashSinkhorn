"""Paired comparisons and a presentation overview from measured outputs only."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PAIRS=[('flash_symmetric','geomloss_online'),('flash_symmetric','geomloss_tensorized'),('flash_alternating','ott_online')]

def main():
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base=ROOT/'sweep_tf32'
    records=[json.loads(p.read_text()) for p in (base/'results').glob('*.json')]
    records=[r for r in records if r.get('status')=='ok']
    if not records: return
    lookup={(r['method'],r['phase'],r['n'],r['d']):r for r in records}
    rows=[]
    for n,d in sorted({(r['n'],r['d']) for r in records}):
        for flash,other in PAIRS:
            for phase in ('forward','backward'):
                a=lookup.get((flash,phase,n,d)); b=lookup.get((other,phase,n,d))
                if a is None or b is None: continue
                row={'n':n,'d':d,'phase':'forward' if phase=='forward' else 'forward_plus_backward',
                    'flash_method':flash,'baseline':other,'flash_ms':a['mean_ms'],
                    'baseline_ms':b['mean_ms'],'baseline_over_flash_runtime':b['mean_ms']/a['mean_ms'],
                    'relative_objective_difference':abs(a['ot_value']-b['ot_value'])/max(abs(a['ot_value']),1e-30),
                    'flash_peak_pytorch_mb':a['peak_pytorch_allocated_mb'],
                    'baseline_peak_pytorch_mb':b['peak_pytorch_allocated_mb']}
                for key in ('gx','gy'):
                    row[key+'_relative_l2_difference']=None
                    row[key+'_max_absolute_difference']=None
                if phase=='backward':
                    paths=[base/'results/gradients'/f'{method}_n{n}_d{d}.npz' for method in (flash,other)]
                    with np.load(paths[0]) as ga, np.load(paths[1]) as gb:
                        for key in ('gx','gy'):
                            u,v=ga[key].astype('float64'),gb[key].astype('float64')
                            row[key+'_relative_l2_difference']=float(np.linalg.norm(u-v)/max(np.linalg.norm(u),1e-30))
                            row[key+'_max_absolute_difference']=float(np.max(np.abs(u-v)))
                rows.append(row)
    if rows:
        with (base/'results/paired_comparisons.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    dims=sorted({r['d'] for r in records})
    fig,axes=plt.subplots(2,len(dims),figsize=(14,7),squeeze=False)
    for col,d in enumerate(dims):
        for row,phase in enumerate(('forward','backward')):
            ax=axes[row,col]
            for method in sorted({r['method'] for r in records}):
                points=sorted([r for r in records if r['phase']==phase and r['d']==d],key=lambda r:r['n'])
                points=[r for r in points if r['method']==method]
                if points: ax.plot([r['n'] for r in points],[r['mean_ms'] for r in points],marker='o',label=method)
            ax.set_title(('Forward' if phase=='forward' else 'Forward + backward')+f', d={d}')
            ax.set_xlabel('Points per cloud'); ax.set_ylabel('Runtime (ms)')
            ax.grid(alpha=.25)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9)
    fig.suptitle('Measured five-implementation comparison — TF32 requested, 10 iterations')
    fig.tight_layout(rect=(0,.10,1,.95))
    (base/'figures').mkdir(exist_ok=True)
    for ext in ('png','pdf','svg'): fig.savefig(base/f'figures/runtime_overview.{ext}',dpi=220)
    plt.close(fig)

if __name__=='__main__': main()
