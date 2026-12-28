"""Rebuild the portable NumPy-only package from the published sensor bank."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile
import numpy as np
from b45_review import get_data,select

CORE = ['b454_budget.py','b455_fault.py','b456_clearance.py','b458_bound.py','b4510_clock.py',
        'b45_review.py','LICENSE','b45/clearance/proof.md','b45/noise/proof.md',
        'b45/clock/proof.md','b45/clock/example.json',
        'b45/clearance/plan.md','b45/clock/schedules.json']


def build():
    data = get_data()
    folder = Path('b45')
    files = {k:Path(k).read_bytes().replace(b'\r\n',b'\n') for k in CORE}
    files['README.md'] = (folder/'portable.md').read_bytes().replace(b'\r\n',b'\n')
    for area in (b'clearance', b'noise', b'clock'):
        old = b'](' + area + b'/proof.md)'
        files['README.md'] = files['README.md'].replace(old, b'](b45/' + area + b'/proof.md)')
    files['b45/clearance/proof.md'] = files['b45/clearance/proof.md'].replace(
        b'](README.md)', b'](https://github.com/2471946656-crypto/OccLoop/blob/main/b45/clearance/README.md)')
    for k in CORE:
        if k.endswith('.md'):
            files[k] = files[k].replace(b'(../fault/README.md)',
                              b'(https://github.com/2471946656-crypto/OccLoop/blob/main/b45/fault/README.md)')
    with BytesIO() as buf:
        np.savez_compressed(buf,**data)
        files['centers.npz'] = buf.getvalue()
    idx = np.flatnonzero(data['U_seed']==79000019)[0]
    for mode in ['naive','high']:
        z = select(data['U_restored'][idx],data['ticks'],mode,2)
        files[f'examples/{mode}.json'] = (json.dumps(z,allow_nan=False,indent=1)+'\n').encode()
    files['SHA256SUMS'] = ''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n'
                               for k,v in sorted(files.items())).encode()
    path = folder/'OccLoop-B45-CPU.zip'
    with zipfile.ZipFile(path,'w') as dst:
        for k,v in sorted(files.items()):
            dst.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    with zipfile.ZipFile(path) as src:
        assert src.testzip() is None
        assert all(src.read(k)==v for k,v in files.items())
    print(path,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    build()
