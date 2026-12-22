"""Atomic JSON and exact-match resume validation; standard library only."""
import hashlib
import json
import math
import os
from pathlib import Path


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fingerprint(root, cfg, method, phase, n, d, strict):
    from importlib.metadata import version, PackageNotFoundError
    packages = {}
    for name in ('torch', 'triton', 'geomloss', 'pykeops', 'ott-jax', 'jax', 'jaxlib', 'flash-sinkhorn'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    meta = {'cfg': cfg, 'method': method, 'phase': phase, 'n': n, 'd': d,
            'strict': strict, 'packages': packages}
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for name in ('run.py', 'checkpoints.py', 'SOURCE_COMMIT.txt'):
        p = Path(root) / name
        if p.exists():
            h.update(name.encode()); h.update(p.read_bytes())
    for name in ('x', 'y', 'a', 'b'):
        h.update((Path(root) / 'inputs' / f'n{n}_d{d}' / f'{name}.f32').read_bytes())
    return h.hexdigest()


def can_resume(path, digest, repetitions, gradient_path=None):
    try:
        r = json.loads(Path(path).read_text())
        if r.get('status') != 'ok' or r.get('fingerprint') != digest:
            return False
        times = r['times_ms']
        if len(times) != repetitions or not all(math.isfinite(t) and t >= 0 for t in times):
            return False
        if not math.isfinite(r['ot_value']):
            return False
        if gradient_path is not None:
            p = Path(gradient_path)
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != r.get('gradients_sha256'):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False
