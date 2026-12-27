"""Independent sensor noise on all four potential flashes, including the second."""
import sys
from pathlib import Path
import numpy as np
from b21_scene import fixture,mapping,episode,crop,LIGHTS,SCENE

ROOT = Path('b22')
# Each tuple selects a new RNG range and a B21 environment profile.
SPLITS = [(240000,990,237000),(241000,360,237000),(242000,900,237000),
          (243000,900,238000),(244000,900,239000),(245000,900,237000),(246000,900,238000),(247000,900,239000)]


def render(s,n,profile,edge=None):
    bg,q,eye = fixture(edge)
    maps = mapping(q)
    twins = np.random.default_rng(s+710000).permutation(n)<n//5
    frames,perm,env = map(np.array,zip(*(episode(s+i,profile,t,bg,maps,eye,independent=True)
                                       for i,t in enumerate(twins))))
    np.savez_compressed(ROOT/f'{s}.npz',frames=frames,patches=crop(frames,q),quads=q,
                        eye=eye,perm=perm,twins=twins,env=env,xml=SCENE,lights=LIGHTS,covered=bg[2:4])
    print(s,flush=True)


if __name__=='__main__':
    for spec in SPLITS:
        render(*spec,Path(sys.argv[1]) if len(sys.argv)>1 else None)
