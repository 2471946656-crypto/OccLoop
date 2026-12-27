"""New V003 test episodes plus reuse of B22 for training. Independent light noise."""
from pathlib import Path
import sys
import numpy as np
import torch
from b21_scene import fixture,mapping,episode,crop,LIGHTS,SCENE
from b22_obs import extract,state,align,trained
from b22_model import posterior
from b212 import cues

ROOT = Path('b23')
TRAIN = (242000,243000,244000)
DEV = (245000,246000,247000)
TEST = (250000,251000,252000)
FOLLOW = (253000,254000,255000)


def render(s,profile,n=900,edge=None):
    bg,q,eye = fixture(edge)
    maps = mapping(q)
    twins = np.random.default_rng(s+710000).permutation(n)<n//5
    frames,perm,env = map(np.array,zip(*(episode(s+i,profile,t,bg,maps,eye,independent=True)
                                       for i,t in enumerate(twins))))
    np.savez_compressed(ROOT/f'{s}.npz',frames=frames,patches=crop(frames,q),quads=q,
                        eye=eye,perm=perm,twins=twins,env=env,xml=SCENE,lights=LIGHTS,covered=bg[2:4])
    print(s,flush=True)


if __name__=='__main__':
    for s,p in zip(TEST+FOLLOW,(237000,238000,239000)*2):
        render(s,p,edge=Path(sys.argv[1]) if len(sys.argv)>1 else None)
