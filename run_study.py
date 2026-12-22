"""Prepare an isolated working directory. GPU use requires --gpu."""
import argparse, json, hashlib, shutil, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('study',choices=[p.parent.name for p in root.glob('*/measure.py')])
parser.add_argument('--gpu',action='store_true')
args=parser.parse_args()
s=root/args.study
dest=root/'runs'/s.name
dest.mkdir(parents=True,exist_ok=False)
synth=s.name.startswith('Appendix')
for file in list(s.glob('*.py'))+list(s.glob('*.json')):
    shutil.copy(file,dest)
shutil.copytree(root/'2.4_Full_solver/source',dest/'source')
shutil.copy(root/('Appendix_B_Convergence_interval' if synth else '3.2_Implementation')/'method.py',dest)
shutil.copy(root/'3.3_Convergence_and_timing/margins.py',dest)
inputs=dest/'inputs'
inputs.mkdir()
for key,meta in json.loads((s/'frozen.json').read_text()).items():
    f=(root/'3.1_Porto_sampling/points.npz' if key=='porto' else
       (root/'Appendix_B_Convergence_interval' if synth else s)/'inputs'/(key+'.npz'))
    if hashlib.sha256(f.read_bytes()).hexdigest()!=meta['sha256']:
        raise ValueError(f'Unexpected input hash for {f}')
    shutil.copy(f,inputs/(key+'.npz'))
def execute(name):
    subprocess.run([sys.executable,name],cwd=dest,check=True)
if (dest/'test_schedule.py').exists():execute('test_schedule.py')
print('Prepared',dest)
if args.gpu:
    execute('measure.py')
    execute('analyze.py')
