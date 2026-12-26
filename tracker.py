"""A tiny online tracker with a leave-winner-out memory gate."""
from dataclasses import dataclass
import numpy as np
from cell import forward


@dataclass
class Blob:
    pos: np.ndarray
    color: np.ndarray
    area: int


def proposals(image):
    """Four-neighbour components of saturated pixels, for toy RGB scenes."""
    pixels = image.astype(np.int16)
    mask = np.ptp(pixels, axis=2) > 70
    unseen = set(zip(*np.where(mask)))
    blobs = []
    while unseen:
        queue = [unseen.pop()]
        for y,x in queue:
            for q in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
                if q in unseen:
                    unseen.remove(q)
                    queue.append(q)
        if len(queue) >= 5:
            y,x = np.asarray(queue).T
            blobs.append(Blob(np.array([x.mean(), y.mean()]), image[y,x].mean(0), len(x)))
    return sorted(blobs,key=lambda a: tuple(a.pos))


class Tracker:
    def __init__(self, params, first, method="gate"):
        self.params = params
        self.method = method
        self.anchor = first
        self.pos = first.pos
        self.v = np.zeros(2)
        self.last = 0
        self.history = []
        self.checks = self.blocks = 0

    def step(self, blobs, t):
        gap = t - self.last
        if gap <= 0:
            raise ValueError("Frames must advance")
        past = self.history[-2] if len(self.history)>=2 else []
        self.history = (self.history + [blobs])[-2:]
        if not blobs:
            return None
        pred = self.pos + gap*self.v
        x = np.zeros((len(blobs)+1,6), dtype="f")
        x[:,3] = min(gap,5)/5
        x[-1,4] = 1
        for i,b in enumerate(blobs):
            x[i,0] = min(5, np.linalg.norm(b.pos-pred)/np.sqrt(self.anchor.area))
            x[i,1] = min(1, np.linalg.norm(b.color-self.anchor.color)/180)
            x[i,2] = abs(np.log(b.area/self.anchor.area))
            if past and self.method in ("motion","motion_one","full","motion_nn"):
                peers = [q for q in past if np.linalg.norm(q.color-b.color)<65]
                if peers:
                    prior = min(peers,key=lambda q: np.linalg.norm(q.pos-b.pos))
                    reverse = (b.pos-prior.pos)/2
                    x[i,5] = min(3,np.linalg.norm(reverse-self.v)/2)
        if self.method in ("nearest","motion_nn"):
            cost = x[:-1,0] + 5*x[:-1,1] + x[:-1,5]
            k = int(cost.argmin())
            if cost[k] > 1.5:
                return None
        else:
            loops = 1 if self.method in ("one","motion_one") else 3
            p = forward(self.params,x[None],loops)[0][0]
            k = int(p.argmax())
            if k == len(blobs):
                return None
            if self.method in ("gate","full") and len(blobs)>1:
                self.checks += 1
                alt = forward(self.params,np.delete(x,k,0)[None],loops)[0][0]
                if alt[-1] < .5:
                    self.blocks += 1
                    return None
        pos = blobs[k].pos
        self.v = .65*(pos-self.pos)/gap + .35*self.v
        self.pos, self.last = pos,t
        return pos
