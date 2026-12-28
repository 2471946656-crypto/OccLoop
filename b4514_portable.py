"""Assemble the NumPy packet demo using only repository modules and public samples."""
import ast
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import zipfile

ROOT = Path('b45/arrow')


def sources():
    seen = set()
    files = [Path('b4514_quickcheck.py')]
    while files:
        p = files.pop()
        if p in seen:
            continue
        seen.add(p)
        tree = ast.parse(p.read_text(encoding='utf-8-sig'))
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.module.startswith('b45'):
                files.append(Path(node.module+'.py'))
    return seen


def main():
    files = sources()|{Path('LICENSE'),ROOT/'model.json',ROOT/'ties.json',ROOT/'examples'/'expected.json'}
    files |= set((ROOT/'examples').glob('*.npz'))
    items = {p.as_posix():p for p in files}
    items['README.md'] = ROOT/'quickstart.md'
    target = ROOT/'OccLoop-B45.14-CPU.zip'
    with zipfile.ZipFile(target,'w') as z:
        for name,p in sorted(items.items()):
            if p.is_absolute() or '..' in p.parts or not p.is_file():
                raise ValueError('Unsafe path')
            content = p.read_bytes()
            if p.suffix!='.npz':
                content = content.replace(b'\r\n',b'\n')
            info = zipfile.ZipInfo(name,date_time=(2026,12,29,0,0,0))
            info.create_system = 3
            info.external_attr = 0o100644<<16
            z.writestr(info,content,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with TemporaryDirectory() as folder, zipfile.ZipFile(target) as z:
        z.extractall(folder)
        subprocess.run([sys.executable,'-E','-s','b4514_quickcheck.py'],cwd=folder,check=True)
    sig = sha256(target.read_bytes()).hexdigest()
    (ROOT/'portable.sha256').write_text(sig+'  '+target.name+'\n',encoding='ascii',newline='\n')
    print(target,len(items),target.stat().st_size,sig)


if __name__=='__main__':
    main()
