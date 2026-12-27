"""Resample only the sensor noise of unobserved light choices."""
from pathlib import Path
import sys
import numpy as np
import torch
from b21_scene import fixture,mapping,episode,crop
from b23_cache import PERM,extract,counter

ROOT = Path('b24')
TEST = (260000,261000,262000)
N,R = 600,4


def render(edge,root=ROOT,splits=TEST,profiles=(237000,238000,239000)):
    bg,q,eye = fixture(edge)
    maps = mapping(q)
    for s,p in zip(splits,profiles):
        twins = np.random.default_rng(s+710000).permutation(N)<N//5
        for r in range(R):
            path = root/f'patch{s}_{r}.npz'
            if path.exists():
                continue
            images,perm,env = map(np.array,zip(*(episode(s+i,p,t,bg,maps,eye,True,r)
                                               for i,t in enumerate(twins))))
            patch = crop(images,q)
            if r:
                with np.load(root/f'patch{s}_0.npz') as ref:
                    assert np.array_equal(ref['patch'][:,:3],patch[:,:3])
                    assert np.array_equal(ref['env'],env) and np.array_equal(ref['perm'],perm)
            np.savez_compressed(path,patch=patch,env=env,perm=perm,twins=twins,quads=q,eye=eye)
            print(path,flush=True)


def prepare(root=ROOT,splits=TEST):
    for s in splits:
        for r in range(R):
            path = root/f'cache{s}_{r}.npz'
            if path.exists():
                continue
            with np.load(root/f'patch{s}_{r}.npz') as f:
                x = torch.from_numpy(f['patch']).float().mean(-1)/255
                y = (f['perm'][:,None]==PERM).all(-1).argmax(-1)
                twins = f['twins']
            d = counter(x,extract(x))
            np.savez_compressed(path,y=y,twins=twins,**{k:v.numpy() for k,v in d.items()})
            print(path,flush=True)


if __name__=='__main__':
    render(Path(sys.argv[1]))
    prepare()
