"""Unannounced order shifts. Metadata is used only for scoring."""
from pathlib import Path
import sys
import numpy as np
from b08_scene import generate
from b12_scene import sensor
from b07 import P

ROOT = Path("b14")
SPLITS = [(130000,3600),(134000,3600)]


def render(edge):
    for start,n in SPLITS:
        g = np.random.default_rng(start+700000)
        mode = np.arange(n//40)%3
        switch = g.integers(15,26,len(mode))
        first = g.integers(6,size=len(mode))
        other = (first+g.integers(1,6,len(mode)))%6
        draw = g.random(n)
        def route(j,p):
            i,t = divmod(j,40)
            changed = t>=switch[i] and mode[i]!=0
            if start==134000 and t>=switch[i]+9:
                changed = False
            if changed and mode[i]==1:
                return p
            if draw[j] < (.78 if start==130000 else .60):
                return P[other[i] if changed else first[i]]
            return p
        generate(edge,ROOT,[(start,n)],route=route)
        sensor(start,n,ROOT,True)
        np.savez(ROOT/f"order{start}.npz",mode=mode,switch=switch,first=first,other=other)


if __name__=="__main__":
    render(Path(sys.argv[1]) if len(sys.argv)>1 else None)
