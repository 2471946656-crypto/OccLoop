"""Fresh dual views and post-render lane lighting changes."""
from pathlib import Path
import sys
import numpy as np
from b08_scene import generate

ROOT = Path('b09')
SPLITS = [(70000,1800),(72000,600),(73000,1800),(75000,1800)]


def sensor(start,n):
    with np.load(ROOT/f'{start}.npz') as f:
        frames,roi = f['frames'],f['roi']
    assert np.all(frames[:,2:4]==frames[:1,2:4])
    def crop(k):
        return np.stack([frames[:,k,y-2:y+2,x-2:x+2] for x,y in roi[k//4,k%2]],1)
    ref = crop(1)
    raw = np.stack([crop(4),crop(5)],1).reshape(-1,30,2,3,4,4,3)
    assert n==len(ref)
    episodes = []
    for i,seq in enumerate(raw):
        rng = np.random.default_rng(start+100000+i)
        amp,rate = (8,.08) if start<73000 else (14,.18)
        phase = rng.uniform(0,2*np.pi,(3,3))
        speed = rng.uniform(.5,1.5,(3,3))*rate
        result = []
        for t,pair in enumerate(seq):
            if start==75000 and t%6==0:
                phase = rng.uniform(0,2*np.pi,(3,3))
            shift = amp*np.sin(phase+speed*t)
            noise = rng.normal(size=pair.shape)*rng.uniform(6,16,(2,1,1,1,1))
            image = pair + shift[None,:,None,None,:]+noise
            if start==75000:
                image[rng.random(pair.shape[:-1])<.08] += 90
            result.append(image.round().clip(0,255).astype('uint8'))
        episodes.append(result)
    np.savez_compressed(ROOT/f'rgb{start}.npz',entry=ref.reshape(-1,30,3,4,4,3),exit=np.array(episodes))


if __name__=='__main__':
    if '--sensor-only' not in sys.argv:
        generate(Path(sys.argv[1]) if len(sys.argv)>1 else None,ROOT,SPLITS)
    for split in SPLITS:
        sensor(*split)
