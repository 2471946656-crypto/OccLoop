"""Dual camera bursts and shifting illumination. Corruption log for scoring only."""
from pathlib import Path
import sys
import numpy as np
from b08_scene import generate

ROOT = Path('b10')
SPLITS = [(80000,800),(81000,2400),(84000,2400)]


def sensor(start,n):
    with np.load(ROOT/f'{start}.npz') as f:
        frames,roi = f['frames'],f['roi']
    assert np.all(frames[:,2:4]==frames[:1,2:4])
    def crop(k):
        return np.stack([frames[:,k,y-2:y+2,x-2:x+2] for x,y in roi[k//4,k%2]],1)
    ref = crop(1).reshape(-1,40,3,4,4,3)
    raw = np.stack([crop(4),crop(5)],1).reshape(-1,40,2,3,4,4,3)
    log = np.zeros((n//40,40),int)
    rgb = np.empty_like(raw)
    for i,seq in enumerate(raw):
        g = np.random.default_rng(200000+start+i)
        phase = g.uniform(0,2*np.pi,(3,3))
        rate = g.uniform(.06,.14,(3,3))*(1 if start==80000 else 1.5)
        for base in (4,16,28):
            j = base+g.integers(4)
            size = g.integers(2,5)
            log[i,j:j+size] = 2 if start==84000 or g.random()<.35 else 1
        for t,pair in enumerate(seq):
            if start==84000 and t in (12,25):
                phase = g.uniform(0,2*np.pi,(3,3))
            light = (8 if start==80000 else 13)*np.sin(phase+rate*t)
            light -= light.mean(0)
            image = pair+light[None,:,None,None,:]+g.normal(0,10,pair.shape)
            if log[i,t]:
                if not log[i,t-1]:
                    lane,cam = g.integers(3),g.integers(2)
                    offset = g.choice([-1,1],3)*g.uniform(14,38,3)
                if log[i,t]==1:
                    image[cam,lane] += offset
                else:
                    image[:,lane] += offset
                    if start==84000:
                        image[:,(lane+1)%3] -= .8*offset
            rgb[i,t] = image.round().clip(0,255)
    np.savez_compressed(ROOT/f'rgb{start}.npz',entry=ref,exit=rgb)
    np.save(ROOT/f'events{start}.npy',log)


if __name__=='__main__':
    if '--sensor-only' not in sys.argv:
        generate(Path(sys.argv[1]) if len(sys.argv)>1 else None,ROOT,SPLITS,(84000,))
    for split in SPLITS:
        sensor(*split)
