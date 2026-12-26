"""Paired exposure histories on identical V003 scenes."""
from pathlib import Path
import sys
import numpy as np
from b08_scene import generate

ROOT = Path('b11')
SPLITS = [(90000,1800),(92000,600),(93000,1800),(95000,1800),(97000,1800)]


def sensor(start,n):
    with np.load(ROOT/f'{start}.npz') as f:
        frames,roi = f['frames'],f['roi']
    assert np.all(frames[:,2:4]==frames[:1,2:4])
    def crop(k):
        return np.stack([frames[:,k,y-2:y+2,x-2:x+2] for x,y in roi[k//4,k%2]],1)
    ref = crop(1).reshape(-1,30,3,4,4,3)
    raw = np.stack([crop(4),crop(5)],1).reshape(-1,30,2,3,4,4,3)
    rgb = np.empty((n//30,2,*raw.shape[1:]),dtype='uint8')
    events = []
    stress = start>=95000
    for i,seq in enumerate(raw):
        g = np.random.default_rng(300000+start+i)
        phase = g.uniform(0,2*np.pi,(3,3))
        speed = g.uniform(.03,.11,(3,3))*(1 if start<93000 else 1.7)
        base = (10 if stress else 6)*np.sin(phase+speed*np.arange(30)[:,None,None])
        base -= base.mean(1,keepdims=True)
        onset = g.integers(6,13)
        end = onset+g.integers(4,7) if stress else onset+g.integers(2,5)
        shift = g.normal(size=(3,3))
        shift -= shift.mean(0)
        shift *= (g.uniform(6,12) if stress else g.uniform(9,15))/shift.std()
        noise = g.normal(0,14 if stress else 9,seq.shape)
        if stress:
            # A separate one-camera glare episode overlaps the environmental event.
            noise[onset-1:end+2,g.integers(2),g.integers(3)] += 30
        for branch,stop in enumerate((end,30)):
            light = base.copy()
            light[onset:stop] += shift
            rgb[i,branch] = (seq+noise+light[:,None,:,None,None,:]).round().clip(0,255)
        assert np.array_equal(rgb[i,0,:end],rgb[i,1,:end])
        events.append((onset,end,base,shift))
    np.savez_compressed(ROOT/f'rgb{start}.npz',entry=ref,exit=rgb)
    np.savez(ROOT/f'events{start}.npz',**dict(zip(['onset','end','base','shift'],map(np.array,zip(*events)))))


if __name__=='__main__':
    if '--sensor-only' not in sys.argv:
        generate(Path(sys.argv[1]) if len(sys.argv)>1 else None,ROOT,SPLITS,(95000,97000))
    for split in SPLITS:
        sensor(*split)
