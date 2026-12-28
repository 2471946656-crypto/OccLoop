"""Bundle recorded decisions and their independent NumPy-only recheck, without the research code."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'b44'/'axis'
FILES = ['recheck.md','recheck.py','design.npz','stable.npz','switched.npz',
         'results.json','exact.json','explore.html']
BUNDLE = ROOT/'b44/OccLoop-B44-evidence.zip'


def main():
    data = io.BytesIO()
    with zipfile.ZipFile(data,'w') as f:
        for file in [*FILES,'LICENSE']:
            source = ROOT/file if file=='LICENSE' else OUT/file
            key = 'README.md' if file=='recheck.md' else file
            buf = source.read_bytes()
            if not file.endswith('.npz'):
                buf = buf.replace(b'\r\n',b'\n')
            info = zipfile.ZipInfo('OccLoop-B44-evidence/'+key,(2026,12,28,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            f.writestr(info,buf)
    payload = data.getvalue()
    with TemporaryDirectory() as dest:
        with zipfile.ZipFile(io.BytesIO(payload)) as f:
            f.extractall(dest)
        work = Path(dest)/'OccLoop-B44-evidence'
        subprocess.run([sys.executable,'recheck.py'],cwd=work,check=True)
    BUNDLE.write_bytes(payload)
    print(len(payload),hashlib.sha256(payload).hexdigest())


if __name__=='__main__':
    main()
