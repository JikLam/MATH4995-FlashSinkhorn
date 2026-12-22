"""Build an allowlisted artifact archive locally on the Pod, without credentials.

This creates a file; it never publishes a server or downloads/extracts secrets.
"""
import hashlib
import json
from pathlib import Path
import tarfile
from checkpoints import atomic_json

ROOT=Path(__file__).resolve().parent

def export(root=ROOT):
    root=Path(root).resolve()
    files=[]
    for folder in ('diagnostic_100_fp32','sweep_tf32'):
        base=root/folder
        for sub in ('inputs','results','figures'):
            for p in (base/sub).rglob('*'):
                if p.is_file() and not p.is_symlink() and p.suffix in ('.f32','.json','.npz','.csv','.png','.pdf','.svg'):
                    if root not in p.resolve().parents:
                        raise RuntimeError('Artifact outside project root')
                    files.append(p)
        for name in ('config.json','gradient_agreement.json','progress.json'):
            p=base/name
            if p.is_file() and not p.is_symlink(): files.append(p)
    for name in ('run.py','checkpoints.py','prepare.py','analyze.py','continue_run.py',
                 'supervise.py','setup_fast.sh','launch_guarded.sh','run_guarded.sh',
                 'export_outputs.py','harvest.py','report_results.py','README.md','config.json','SOURCE_COMMIT.txt'):
        p=root/name
        if p.is_file() and not p.is_symlink(): files.append(p)
    for name in ('pip-freeze.txt','nvidia-smi.txt','nvcc.txt','preflight.txt'):
        p=root/'environment'/name
        if p.is_file() and not p.is_symlink(): files.append(p)
    for p in (root/'source').rglob('*'):
        if p.is_file() and not p.is_symlink() and not any(part in ('.git','__pycache__','.venv') for part in p.parts):
            if p.suffix in ('.py','.toml','.md') or p.name=='LICENSE': files.append(p)
    # Full logs remain on persistent storage. No arbitrary log/environment dump
    # enters an archive intended for download.
    if any(root not in p.resolve().parents for p in files):
        raise RuntimeError('Artifact outside project root')
    entries=[{'path':str(p.relative_to(root)),'bytes':p.stat().st_size,
              'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(set(files))]
    atomic_json(root/'artifact-manifest.json',{'files':entries,
        'excluded':'Credentials, virtual environments, caches, arbitrary logs and environment dumps. Logs remain on persistent storage.'})
    archive=root/'experiment-artifacts.tar.gz'
    tmp=root/'experiment-artifacts.partial.tar.gz'
    with tarfile.open(tmp,'w:gz') as t:
        for p in sorted(set(files)):
            t.add(p,arcname=str(p.relative_to(root)),recursive=False)
        t.add(root/'artifact-manifest.json',arcname='artifact-manifest.json')
    tmp.replace(archive)
    return archive

if __name__=='__main__':
    print(export())
