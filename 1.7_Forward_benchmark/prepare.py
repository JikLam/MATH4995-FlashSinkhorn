"""Generate inspectable FP32 inputs using only the Python standard library."""
import array
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent

def generate(root=ROOT, smoke=False):
    cfg = json.loads((ROOT / 'config.json').read_text())
    cases = [(64, 4)] if smoke else [(n, d) for d in cfg['dims'] for n in cfg['sizes']]
    records = []
    for n, d in cases:
        dest = root / 'inputs' / f'n{n}_d{d}'
        dest.mkdir(parents=True, exist_ok=True)
        seed = cfg['seed'] + n * 1009 + d
        rng = random.Random(seed)
        for name, count in [('x', n*d), ('y', n*d), ('a', n), ('b', n)]:
            values = array.array('f', (rng.random() for _ in range(count))) if name in ('x','y') else array.array('f', [1/n]*n)
            if sys.byteorder != 'little':
                values.byteswap()
            path = dest / f'{name}.f32'
            path.write_bytes(values.tobytes())
            records.append({'file': str(path.relative_to(root)), 'shape': [n,d] if name in ('x','y') else [n], 'dtype': 'little-endian float32', 'seed': seed, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / 'inputs' / 'manifest.json').write_text(json.dumps(records, indent=2))
    return records

if __name__ == '__main__':
    generate(smoke='--smoke' in sys.argv)
