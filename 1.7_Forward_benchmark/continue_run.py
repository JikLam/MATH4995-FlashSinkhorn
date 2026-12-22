"""Prepare separate convergence diagnostic and remaining benchmark directories."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def execute(name, cfg, strict):
    target=ROOT/name
    target.mkdir(exist_ok=True)
    if (target/'config.json').exists() and json.loads((target/'config.json').read_text())!=cfg:
        raise RuntimeError(f'Existing {name} has different settings; preserve it and use a new run directory')
    for f in ['run.py','prepare.py','analyze.py','checkpoints.py','SOURCE_COMMIT.txt']:
        dst=target/f
        if dst.exists() and dst.read_bytes()!=(ROOT/f).read_bytes():
            raise RuntimeError(f'Existing run uses different code: {dst}; choose a new directory')
        if not dst.exists(): shutil.copy2(ROOT/f,dst)
    (target/'config.json').write_text(json.dumps(cfg,indent=2))
    subprocess.run([sys.executable,str(target/'prepare.py')],check=True)
    cmd=[sys.executable,str(target/'run.py')]
    if strict: cmd.append('--strict-fp32')
    subprocess.run(cmd,check=True)
    # Diagnostic convergence results are not timing claims.
    subprocess.run([sys.executable,str(target/'analyze.py')],check=True)

def main():
    cfg=json.loads((ROOT/'config.json').read_text())
    cfg.update(sizes=[5000],dims=[64],iterations=100,warmup=2,forward_repetitions=3,backward_repetitions=3,methods=['flash_alternating','ott_online'])
    execute('diagnostic_100_fp32',cfg,True)
    import numpy as np
    p=ROOT/'diagnostic_100_fp32/results/gradients'
    a=np.load(p/'flash_alternating_n5000_d64.npz'); b=np.load(p/'ott_online_n5000_d64.npz')
    differences={k:float(np.linalg.norm(a[k]-b[k])/max(np.linalg.norm(a[k]),1e-30)) for k in ['gx','gy']}
    (ROOT/'diagnostic_100_fp32/gradient_agreement.json').write_text(json.dumps(differences,indent=2))
    print('100-iteration gradient differences:',differences,flush=True)
    if max(differences.values())>.01:
        raise RuntimeError('Gradient mismatch remains above 1% after 100 iterations; stop for diagnosis, not a paper acceptance threshold')
    cfg=json.loads((ROOT/'config.json').read_text())
    execute('sweep_tf32',cfg,False)
    (ROOT/'COMPLETE').write_text('Diagnostic and six-configuration TF32 sweep completed.\n')

if __name__=='__main__': main()
