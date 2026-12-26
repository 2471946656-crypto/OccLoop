"""B05: causal second-view selection. No simulator dependency for inference."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from occv2 import Joint,load_model
from tracker import proposals
from recover import WEIGHTS

POLICIES=("front","early","third","geometry","learned","dense")


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def mark(im):
    r,g,b=im.astype(int).transpose(2,0,1)
    counts=[int(((g>r+75)&(g>b+75)).sum()),int(((b>r+75)&(b>g+75)).sum())]
    return int(np.argmax(counts)) if max(counts)>=12 else None


def front(folder):
    missing=0
    start=None
    last=0
    with (folder/"frames.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            t=int(row["frame"])
            image=rgb(folder/"overview"/row["file"])
            boxes=proposals(image)
            x=np.where(image[:,:,0]>195)[1]
            d=float(row["travel_px"])
            speed=d-last
            last=d
            if t==0:
                cover=np.where(image[48,:,0]==97)[0]
                model=Joint(boxes[0],d,[int(cover.min()),int(cover.max()+1)],load_model(WEIGHTS))
                radius=(x.max()-x.min())/2
                # Projected slot is the central gap in the front view of the overhead plate.
                edges=[]
                for line in image[:40,:,0]:
                    runs=np.flatnonzero(np.diff((line==184).astype(int)))
                    if len(runs)==4:
                        edges.append([(runs[1]+runs[2]+1)/2,(runs[2]-runs[1])/2])
                center,half=np.median(edges,axis=0)
                continue
            pos,_=model.step(t,boxes,d)
            if not len(x):
                missing+=1
            elif missing>=2 and start is None:
                start=t
            if start is not None:
                offset=float(x.max()-radius-center)
                # All quantities measured using the current or past overview.
                yield t,t-start,pos,np.array([offset,half,speed,x.max()-x.min()+1],float)
                if t==start+4:
                    return
    raise ValueError("No complete exit window")


def features(x):
    delta,width,speed,span=np.moveaxis(x,-1,0)
    return np.stack([delta/6,abs(delta)/6,width/4,speed/4,span/10,(delta/6)**2],axis=-1)


def fit(root):
    # A 97-parameter tanh network estimating probability of legibility.
    X,y=[],[]
    for seed in range(20000,20032):
        folder=root/str(seed)/"return"
        for t,i,pos,x in front(folder):
            X.append(x)
            y.append(mark(rgb(folder/"top"/f"{t:03}.png")) is not None)
    x=features(np.array(X))
    y=np.array(y,float)
    rng=np.random.default_rng(505)
    w=rng.normal(0,.4,(6,12))
    b=np.zeros(12)
    v=rng.normal(0,.4,12)
    c=0.
    for _ in range(2000):
        h=np.tanh(x@w+b)
        e=(1/(1+np.exp(-(h@v+c)))-y)/len(y)
        dz=e[:,None]*v*(1-h*h)
        v-=.18*(h.T@e)
        c-=.18*e.sum()
        w-=.18*(x.T@dz)
        b-=.18*dz.sum(0)
    return w,b,v,c


def probability(x,net):
    w,b,v,c=net
    return float(1/(1+np.exp(-(np.tanh(features(x)@w+b)@v+c))))


def decide(folder,policy,net,reader=rgb,wait=False):
    queries=[]
    def read(t):
        queries.append(t)
        return mark(reader(folder/"top"/f"{t:03}.png"))
    ref=read(0) if policy!="front" else None
    result="abstain"
    picked=None
    selected=None
    for t,i,pos,x in front(folder):
        if wait and result=="same" and selected is None:
            picked,selected=t,pos
            if pos is not None:
                break
            continue
        if policy=="front":
            return "same",queries,t,pos
        trigger=(policy in ("early","dense") or (policy=="third" and i==2) or
                 (policy=="geometry" and x[0]>=-x[2]/2) or
                 (policy=="learned" and probability(x,net)>=.99) or i==4)
        if trigger:
            observed=read(t)
            if result=="abstain":
                picked,selected=t,pos
                if observed is not None and ref is not None:
                    result="same" if observed==ref else "different"
            if policy!="dense" and not (wait and result=="same" and pos is None):
                break
    return result,queries,picked,selected


def load_net(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[f"arr_{i}"] for i in range(4)]


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--policy",choices=POLICIES,default="learned")
    p.add_argument("--wait",action="store_true",help="Wait for a position inside the same five frames")
    a=p.parse_args()
    if a.wait and a.policy not in ("geometry","learned"):
        p.error("Wait mode supports geometry and learned")
    print(decide(a.folder,a.policy,
          load_net(Path(__file__).parent/"b05/net.npz"),wait=a.wait))
