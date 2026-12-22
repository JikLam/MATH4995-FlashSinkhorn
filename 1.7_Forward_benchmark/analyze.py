"""Generate tables and scientific plots from real worker outputs only."""
import csv
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent

def main():
    rows=[json.loads(p.read_text()) for p in (ROOT/'results').glob('*.json')]
    if not rows:
        raise RuntimeError('No results: refusing to generate result figures')
    if any(r['status']!='ok' for r in rows):
        raise RuntimeError('Failed workers present; resolve or report failures before plotting')
    dest=ROOT/'figures'
    dest.mkdir(exist_ok=True)
    summary=[]
    for r in rows:
        ref='flash_alternating' if r['method'] in ('ott_online','flash_alternating') else 'flash_symmetric'
        base=next((s for s in rows if s['method']==ref and (s['phase'],s['n'],s['d'])==(r['phase'],r['n'],r['d'])),None)
        summary.append({k:r[k] for k in ('method','phase','n','d','mean_ms','ot_value','peak_pytorch_allocated_mb','timer')})
        summary[-1].update(std_ms=statistics.stdev(r['times_ms']),median_ms=statistics.median(r['times_ms']),speedup_vs_flash=r['mean_ms']/base['mean_ms'] if base else None,relative_ot_difference=abs(r['ot_value']-base['ot_value'])/max(abs(base['ot_value']),1e-30) if base else None)
    with (ROOT/'results'/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for phase in ('forward','backward'):
        for d in sorted({r['d'] for r in rows}):
            for metric,label in [('mean_ms','Mean runtime (ms)'),('peak_pytorch_allocated_mb','Peak PyTorch allocation (MB)')]:
                fig,ax=plt.subplots(figsize=(8,5))
                for method in sorted({r['method'] for r in rows}):
                    selected=sorted([r for r in rows if r['phase']==phase and r['d']==d and r['method']==method and r[metric] is not None],key=lambda r:r['n'])
                    if selected: ax.plot([r['n'] for r in selected],[r[metric] for r in selected],marker='o',label=method)
                phase_label='Forward' if phase=='forward' else 'Forward + backward'
                ax.set(xlabel='Points per cloud (n=m)',ylabel=label,title=f'{phase_label}, d={d}')
                ax.legend(fontsize=8); ax.grid(alpha=.25); fig.tight_layout()
                for ext in ('png','pdf','svg'): fig.savefig(dest/f'{phase}_d{d}_{metric}.{ext}',dpi=220)
                plt.close(fig)

if __name__=='__main__': main()
