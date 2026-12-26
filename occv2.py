"""OccLoop-V2: joint reference set scoring, with no access to simulator truth at inference."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from calibrated import complete
from cell import forward, loss_grad
from tracker import proposals

D = 11


def observations(folder):
    with (folder/"encoder.csv").open(newline="") as f:
        for t,r in enumerate(csv.DictReader(f)):
            with Image.open(folder/r["file"]) as im:
                yield t,proposals(np.asarray(im.convert("RGB"))),float(r["travel_px"])


class Joint:
    def __init__(self, first, d, cover, weights=None, loops=3):
        self.first,self.initial,self.cover=first,d,cover
        self.weights,self.loops=weights,loops
        self.last=0
        self.ratios=[]
        self.recent=first.pos-[d,0]

    def encode(self,t,blobs,d):
        candidates=complete(blobs,self.first,self.cover)
        scale=np.sqrt(self.first.area)
        gain=np.median(self.ratios) if self.ratios else 1.
        a=self.first.pos+[gain*(d-self.initial),0]
        b=self.recent+[d,0]
        x=np.zeros((len(candidates)+1,D),dtype="f")
        x[:,6]=np.clip((a[0]-b[0])/scale,-3,3)
        x[:,7]=min(1,(t-self.last)/12)
        x[:,8]=np.clip(min(a[0]-self.cover[0],self.cover[1]-a[0])/scale,-2,2)
        x[-1,-1]=1
        for i,q in enumerate(candidates):
            da,db=(q.pos-a)/scale,(q.pos-b)/scale
            x[i,:6]=[da[0],db[0],np.linalg.norm(da),np.linalg.norm(db),
                     abs(np.log(q.area/self.first.area)),np.linalg.norm(q.color-self.first.color)/180]
            x[i,9]=min(abs(q.pos[0]-edge) for edge in self.cover)/scale
        return candidates,np.clip(x,-4,4)

    def accept(self,t,d,pos):
        self.last=t
        self.recent=pos-[d,0]
        if d-self.initial>=14:
            ratio=(pos[0]-self.first.pos[0])/(d-self.initial)
            if .8<=ratio<=1.2:
                self.ratios=(self.ratios+[ratio])[-15:]

    def step(self,t,blobs,d):
        if not np.isfinite(d) or not blobs:
            return None,"missing"
        cand,x=self.encode(t,blobs,d)
        if self.weights is None:
            cost=x[:-1,2:4].mean(1)+x[:-1,4]+5*x[:-1,5]
            k=int(cost.argmin())
            if cost[k]>1.2:
                return None,"reject"
        else:
            p=forward(self.weights,x[None],self.loops)[0][0]
            k=int(p.argmax())
            if k==len(cand):
                return None,"reject"
        pos=cand[k].pos
        self.accept(t,d,pos)
        return pos,"update"


def samples(root):
    """Teacher-forced training using the former A01 benchmark, never B01."""
    examples=[]
    for path in sorted(root.glob("*/*/encoder.csv")):
        folder=path.parent
        with (folder/"truth.csv").open(newline="") as f:
            gt=list(csv.DictReader(f))
        for t,blobs,d in observations(folder):
            if not t:
                first=min(blobs,key=lambda b:abs(b.pos[0]-14))
                model=Joint(first,d,json.loads((folder/"cover.json").read_text()))
                continue
            if not blobs or not np.isfinite(d):
                continue
            cand,x=model.encode(t,blobs,d)
            pos=np.array([int(gt[t][k]) for k in ("x","y")])
            distances=[np.linalg.norm(c.pos-pos) for c in cand]
            k=int(np.argmin(distances))
            if int(gt[t]["visible_pixels"])==0 or distances[k]>3:
                k=len(cand)
            else:
                model.accept(t,d,cand[k].pos)
            examples.append((x,k))
    return examples


def fit(examples,loops=3,remove=True,seed=42):
    groups={}
    for x,k in examples:
        groups.setdefault(len(x),[]).append((x,k))
        if remove and k<len(x)-1 and len(x)>2:
            groups.setdefault(len(x)-1,[]).append((np.delete(x,k,axis=0),len(x)-2))
    rng=np.random.default_rng(seed)
    weights=[rng.normal(0,.17,s).astype("f") for s in
             [(D,16),(16,16),(16,16),(16,),(16,1)]]
    mom,var=[[np.zeros_like(p) for p in weights] for _ in range(2)]
    sizes=list(groups)
    freq=np.array([len(groups[n]) for n in sizes])
    for step in range(1,501):
        pool=groups[rng.choice(sizes,p=freq/freq.sum())]
        batch=[pool[i] for i in rng.integers(len(pool),size=64)]
        x,y=map(np.array,zip(*batch))
        _,grads=loss_grad(weights,x,y,loops)
        for p,g,m,v in zip(weights,grads,mom,var):
            m[:]=.9*m+.1*g
            v[:]=.999*v+.001*g*g
            p-=.006*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return weights


CONFIG={"one":(1,True,42),"no_remove":(3,False,42),"v2":(3,True,42),
        "v2_43":(3,True,43),"v2_44":(3,True,44)}


def train(root,out):
    out.mkdir(parents=True,exist_ok=False)
    data=samples(root)
    if len(list(root.glob("*/*/encoder.csv")))!=64:
        raise ValueError("Expected extracted A01 archive")
    for name,args in CONFIG.items():
        params=fit(data,*args)
        np.savez(out/(name+".npz"),*params)
    print(len(data),"training examples before removal")


def load_model(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[f"arr_{i}"] for i in range(5)]


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--point",type=float,nargs=2,required=True)
    p.add_argument("--weights",type=Path,default=Path(__file__).parent/"v2/weights/v2.npz")
    a=p.parse_args()
    print("frame,x,y,state")
    for t,blobs,d in observations(a.folder):
        if not t:
            if not np.isfinite(d) or not blobs:
                raise ValueError("Need valid first frame")
            first=min(blobs,key=lambda q:np.linalg.norm(q.pos-a.point))
            model=Joint(first,d,json.loads((a.folder/"cover.json").read_text()),load_model(a.weights))
            pos,state=first.pos,"init"
        else:
            pos,state=model.step(t,blobs,d)
        print(t,*(pos if pos is not None else ["",""]),state,sep=",")
