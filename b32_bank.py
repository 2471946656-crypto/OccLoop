"""Fresh B31 kinematics, with optional transparent-roof snapshots. Every raw pair retained."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from b31_scene import cameras,sample,render,PERM,T
from b31_observe import extract

ROOT = Path('b32')
DEV = 370000
TEST = (380000,390000)
GRID = np.arange(9)/8


def build(s,edge):
    n,k = (360,20) if s==DEV else (600,50)
    hom = cameras(edge)
    shift = s==390000
    rows,chunk = [],[]
    for family in range(n+2*k):
        kind = 0 if family<n else 1 if family<n+k else 2
        seed = s+family
        twin = kind==1 or (kind==0 and family%2==0)
        params,choices,lim = sample(seed,kind,shift)
        for j,label in enumerate(choices):
            main = render(seed,params,PERM[label],twin,hom,shift)
            extra = render(seed,params,PERM[label],twin,hom,shift,GRID)
            chunk.append(np.concatenate([main,extra]))
            rows.append((seed,kind,twin,label,params,lim[j],extract(main,hom)))
            if len(chunk)==120:
                np.savez_compressed(ROOT/f'images{s}_{len(rows)//120-1:02}.npz',frames=np.stack(chunk))
                chunk = []
    assert not chunk
    np.savez_compressed(ROOT/f'tracks{s}.npz',hom=hom,time=T,grid=GRID,
                        **dict(zip(('seed','kind','twin','label','params','bounds','observed'),map(np.stack,zip(*rows)))))
    print(s,len(rows),flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build,(DEV,)+TEST,[Path(sys.argv[1]) if len(sys.argv)>1 else None]*3))
