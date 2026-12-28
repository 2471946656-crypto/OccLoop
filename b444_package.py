"""Assemble and smoke-test the small research demo. No git checkout required to run it."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

ROOT = Path(__file__).resolve().parent
EDGE = ROOT/'b44/edge'
ZIP = ROOT/'b44/OccLoop-B44-edge.zip'
FILES = ['README.md','occ_edge.py','kernels.py','perception.py','weights.npz','config.json',
         'sample.npz','test_edge.py','verification.json','physical.json','latency.csv','latency.json']


def package():
    content = io.BytesIO()
    with zipfile.ZipFile(content,'w') as archive:
        for key in [*FILES,'LICENSE']:
            source = ROOT/key if key=='LICENSE' else EDGE/key
            name = 'OccLoop-B44-edge/'+key
            data = source.read_bytes()
            if key=='README.md':
                doc = data.decode('utf-8').replace('../mixture/README.md',
                    'https://github.com/2471946656-crypto/OccLoop/blob/main/b44/mixture/README.md')
                data = doc.replace('verify.py、check_physics.py 和 latency.py',
                    '[整库核对脚本](https://github.com/2471946656-crypto/OccLoop/tree/main/b44/edge)中的 verify.py、check_physics.py 和 latency.py').encode('utf-8')
            if key.endswith(('.py','.md','.json')) or key=='LICENSE':
                data = data.replace(b'\r\n',b'\n')
            entry = zipfile.ZipInfo(name,(2026,12,28,0,0,0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry,data)
    payload = content.getvalue()
    with TemporaryDirectory() as folder:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(folder)
        work = Path(folder)/'OccLoop-B44-edge'
        subprocess.run([sys.executable,'test_edge.py'],cwd=work,check=True)
        for name in ['physical','learned']:
            output = subprocess.check_output([sys.executable,'occ_edge.py','--policy',name],cwd=work)
            d = json.loads(output)
            assert d['exit_to_entry']==[3,1,2] and d['policy']==name
    ZIP.write_bytes(payload)
    print(len(payload),hashlib.sha256(payload).hexdigest())


if __name__=='__main__':
    package()
