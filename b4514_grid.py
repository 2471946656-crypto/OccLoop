"""Development/test split and equal-dose shutter protocol, OccLoop B45.14."""
from pathlib import Path
import numpy as np
from b4513_grid import TIMES, V, ERROR, D, A, OMEGA, SLEW, save, npz, digest

ROOT = Path('b45/arrow')
ARMS = ('flat','ramp','offset')
LAWS = 'TQRBUXSJL'
SPLITS = {'fit':dict(T=640,R=320,B=320,S=320),
          'select':dict(T=320,R=160,B=160,S=160),
          'test':dict.fromkeys(LAWS,640)}
FAMILIES = [(split,k) for split,laws in SPLITS.items() for k in laws]
N = 80
TAPS = np.arange(-4,5)
MASS = np.stack([np.full(9,.5),.5+.45*TAPS/4,.75*(TAPS>=-1)])
WEIGHTS = np.stack([MASS,MASS[:,::-1]],axis=1)/4.5
MEAN_LAG = .375
H,W = 120,160


def protocol():
    with np.load('b45/design.npz') as f:
        d = dict(hom=f['hom'],time=TIMES,taps=TAPS,mass=MASS,arms=ARMS,
                 limits=[V,ERROR,D,A,OMEGA,SLEW])
    all_seeds = []
    for k,(part,law) in enumerate(FAMILIES):
        seed,release,slot = [],[],[]
        for j in range(SPLITS[part][law]//20):
            seed.extend(114000000+k*100000+j*100+np.random.default_rng([451401,k,j]).permutation(20))
            release.extend(np.random.default_rng([451402,k,j]).permutation(20)<(18 if part=='test' else 20))
            slot.extend(np.random.default_rng([451403,k,j]).permutation(20)%4)
        name = part+'_'+law+'_'
        d[name+'seed'] = np.array(seed)
        d[name+'keep'] = np.array(release)
        # -1 denotes paired worlds. For controls 0 denotes a clean acquisition.
        d[name+'slot'] = np.full(len(seed),-1,int) if law in 'TQ' else np.array(slot)
        all_seeds.extend(seed)
    if len(all_seeds)!=len(set(all_seeds)):
        raise ValueError('Overlapping carriers')
    return d


def shards(part,law):
    return range(SPLITS[part][law]//N)


def file(part,law,j):
    return ROOT/'bank'/f'{part}_{law}_{j:02d}.npz'


def weights(command):
    """[arm,time,camera,tap], with opposite time codes on the cameras."""
    s = np.asarray(command)
    if s.shape!=(9,) or not np.isin(s,[-1,1]).all():
        raise ValueError('Expected nine shutter polarities')
    return np.where(s[None,:,None,None]>0,WEIGHTS[:,None],WEIGHTS[:,None,::-1])


def pack(frames):
    """Lossless sparse storage of the final uint8 images, including black background."""
    if frames.shape[-2:]!=(H,W) or frames.dtype!=np.uint8:
        raise ValueError('Wrong frame format')
    x = frames.reshape(-1,H*W)
    r,p = np.nonzero(x)
    return dict(counts=np.bincount(r,minlength=len(x)).astype('u2').reshape(frames.shape[:-2]),
                index=p.astype('u2'),pixels=x[r,p])


def unpack(data):
    counts = data['counts']
    r = np.repeat(np.arange(counts.size),counts.ravel())
    x = np.zeros((counts.size,H*W),'u1')
    x[r,data['index']] = data['pixels']
    return x.reshape(*counts.shape,H,W)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    npz(ROOT/'design.npz',**protocol())
    print('fresh groups', {part:sum(laws.values()) for part,laws in SPLITS.items()})
