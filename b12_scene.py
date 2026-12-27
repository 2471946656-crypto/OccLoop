"""B12 matched controls, using the V003 camera interface."""
from pathlib import Path
import sys
import numpy as np
from b08_scene import generate

ROOT = Path('b12')
SPLITS = [(100000,1200),(102000,2400),(105000,2400),(108000,2400),(111000,2400)]


def sensor(start,n,root=ROOT,hard=False):
    with np.load(root/f'{start}.npz') as f:
        frames,roi = f['frames'],f['roi']
    assert np.all(frames[:,2:4]==frames[:1,2:4])
    def crop(k):
        return np.stack([frames[:,k,y-2:y+2,x-2:x+2] for x,y in roi[k//4,k%2]],1)
    ref = crop(1).reshape(-1,40,3,4,4,3)
    raw = np.stack([crop(5),crop(4)],1).reshape(-1,40,2,3,4,4,3)
    rgb = np.empty((n//40,2,*raw.shape[1:]),dtype='uint8')
    events = []
    stress = hard or start in (105000,111000,114000)
    for i,seq in enumerate(raw):
        g = np.random.default_rng(420000+start+i)
        phase = g.uniform(0,2*np.pi,(3,3))
        speed = g.uniform(.03,.12,(3,3))*(1.65 if stress else 1)
        base = (9 if stress else 5)*np.sin(phase+speed*np.arange(40)[:,None,None])
        base -= base.mean(1,keepdims=True)
        noise = g.normal(0,13 if stress else 9,seq.shape)
        glare = np.zeros((40,2),int)
        for j in g.choice(38,6 if stress else 4,replace=False):
            cam = int(g.random()<.3)
            lane = g.integers(3)
            span = 2 if stress else 1
            glare[j:j+span,cam] = 1
            noise[j:j+span,cam,lane] += g.uniform(19,37)
        # A short excursion, a lasting step, then a second excursion
        # around the new normal. No controller receives the schedule.
        t1,t2,t3 = [int(g.integers(k,k+5)) for k in [4,15,27]]
        a,b = g.integers(2,6,2)
        step = g.normal(size=(3,3,3))
        step -= step.mean(1,keepdims=True)
        amplitude = g.uniform(6,12,3) if stress else g.uniform(9,15,3)
        step *= (amplitude/step.std((1,2)))[:,None,None]
        jump = np.zeros_like(base)
        jump[t1:t1+a] += step[0]
        jump[t2:] += step[1]
        jump[t3:t3+b] += step[2]
        for branch in range(2):
            light = base+branch*jump
            rgb[i,branch] = (seq+noise+light[:,None,:,None,None,:]).round().clip(0,255)
        assert np.array_equal(rgb[i,0,:t1],rgb[i,1,:t1])
        events.append(([t1,t1+a,t2,t3,t3+b],base,jump,glare))
    np.savez_compressed(root/f'rgb{start}.npz',entry=ref,exit=rgb)
    np.savez(root/f'events{start}.npz',**dict(zip(['changes','base','jump','glare'],map(np.array,zip(*events)))))


def order_rate(index):
    mode = index//1200
    late = index%40>=20
    return .75*int(mode==1 or (mode==2 and not late) or (mode==3 and late))


if __name__=='__main__':
    if '--order' in sys.argv:
        edge = Path(sys.argv[1]) if sys.argv[1]!='--order' else None
        generate(edge,ROOT,[(114000,4800)],order_rate=order_rate)
        sensor(114000,4800)
        sys.exit(0)
    if '--sensor-only' not in sys.argv:
        generate(Path(sys.argv[1]) if len(sys.argv)>1 else None,ROOT,SPLITS,(105000,111000))
    for split in SPLITS:
        sensor(*split)
