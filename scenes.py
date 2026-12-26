"""Paired procedural RGB videos with controlled occlusion and identity ambiguity."""
import numpy as np


def clip(seed, decoy=True, frames=36):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-1,1)
    speed = rng.uniform(1.8,2.2)
    start = int(rng.integers(11,16))
    length = int(rng.integers(3,9))
    dy = rng.choice([-1,1])*int(rng.integers(4,14))
    for t in range(frames):
        im = np.full((64,96,3),[15,25,39],np.uint8)
        x = round(9 + speed*t)
        y = round(30 + 5*np.sin(.15*t+phase))
        def square(a,b,color):
            im[b-3:b+4,a-3:a+4] = color
        square(79-t,50,(30,200,125))
        hidden = start <= t < start+length
        if not hidden:
            square(x,y,(228,66,52))
        else:
            im[y-6:y+7,x-6:x+7] = 95
        # Foreground impostor crosses the hidden trajectory.
        if decoy:
            u = t - (start+length//2)
            dx = -3*u if hidden else -np.sign(u)*max(8,3*abs(u))
            square(int(np.clip(x+dx,4,91)),y+int(round(dy*np.tanh(u/5))),(228,66,52))
        yield im,np.array([x,y]),hidden
