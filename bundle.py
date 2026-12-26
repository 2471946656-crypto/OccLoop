"""Publish small self-contained input bundles, never local environment files."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from PIL import Image
from scenes import clip


def pack(src, dest):
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                z.write(path,path.relative_to(src).as_posix())


def original(out):
    out.mkdir(parents=True,exist_ok=False)
    with (out/"truth.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","decoy","frame","x","y","hidden"])
        for seed in range(100,132):
            for decoy in (0,1):
                folder=out/str(seed)/str(decoy)
                folder.mkdir(parents=True)
                for i,(rgb,xy,h) in enumerate(clip(seed,bool(decoy))):
                    Image.fromarray(rgb).save(folder/f"{i:03}.png")
                    w.writerow([seed,decoy,i,*xy,int(h)])


def verify(directory):
    manifest=json.loads((directory/"manifest.json").read_text())
    for name,expected in manifest.items():
        with ZipFile(directory/name) as z:
            if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(name)
            for path in z.namelist():
                if z.read(path) is None:
                    raise ValueError(path)
            if "sha256.json" in z.namelist():
                for path,digest in json.loads(z.read("sha256.json")).items():
                    if hashlib.sha256(z.read(path)).hexdigest()!=digest:
                        raise ValueError(path)
            print(name,sum(path.endswith(".png") for path in z.namelist()),"PNG verified")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=Path,help="Fresh output directory for generating both datasets")
    args=p.parse_args()
    if args.build:
        from conveyor import run
        dest=args.build
        run(dest/"belt",range(200,216))
        original(dest/"original")
        for name in ("belt","original"):
            pack(dest/name,dest/(name+".zip"))
        (dest/"manifest.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                                     for p in sorted(dest.glob("*.zip"))},indent=2))
        verify(dest)
    else:
        verify(Path(__file__).parent/"data")
