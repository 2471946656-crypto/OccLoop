"""Replay a closed three-part group from two RGB observations."""
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile
import csv
import json
import numpy as np
from PIL import Image
import cell
from tracker import proposals

P = np.array(list(permutations(range(3))))
OUT = Path("b06")


def read_rgb(image):
    blobs = sorted(proposals(image), key=lambda b: -b.pos[1])
    assert len(blobs) == 3
    return np.array([[*b.pos,*b.color] for b in blobs])


def features(before, after):
    residual = after[P] - before
    residual -= residual.mean(axis=1,keepdims=True)
    dx = np.abs(residual[:,:,0])/4
    dy = np.abs(residual[:,:,1])/21
    color = np.linalg.norm(residual[:,:,2:],axis=2)/10
    # Sorted pair discrepancies cancel a common lighting shift.
    pair = np.linalg.norm(np.diff(residual[:,[0,1,2,0],2:],axis=1),axis=2)/10
    return np.column_stack([dx.mean(1), (dx**2).mean(1), color.mean(1),
                            *np.sort(pair,axis=1).T, (dy**2).mean(1),
                            (color**2).mean(1)]).astype('f')


def dataset(bundle='inputs.zip'):
    with ZipFile(OUT/bundle) as z:
        def image(name):
            with z.open(name) as f:
                return np.array(Image.open(f))
        for name in sorted(z.namelist()):
            if not name.endswith('/truth.txt'):
                continue
            folder = name.split('/')[0]
            mode, seed = folder.split('-')
            for view in ['top','overview']:
                for t in (2,3,4):
                    assert not proposals(image(f'{folder}/{view}{t}.png')), folder
            x = features(*(read_rgb(image(f'{folder}/top{t}.png')) for t in [1,5]))
            label = list(map(int,z.read(name).decode()))
            y = int(np.flatnonzero((P==label).all(1))[0])
            for target in range(6) if mode=='twin' else [y]:
                yield mode,int(seed),x,target


def train(x,y,loops):
    params = cell.init()
    m,v = [np.zeros_like(w) for w in params],[np.zeros_like(w) for w in params]
    for i in range(1,151):
        _,grad = cell.loss_grad(params,x,y,loops)
        for w,g,a,b in zip(params,grad,m,v):
            a[:] = .9*a+.1*g
            b[:] = .999*b+.001*g*g
            w -= .008*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-7)
    return params


def rule(x,y,val,appearance):
    candidates = []
    for j in (0,1):
        for lane in (0,.05,.25,1,4):
            for k in ([2,3,7] if appearance else [2]):
                for weight in ([.125,.25,.5,1,2,4,8,16] if appearance else [0]):
                    score = -x[:,:,j]-lane*x[:,:,6]-weight*x[:,:,k]
                    acc = (score[val].argmax(1)==y[val]).mean()
                    candidates.append((acc,score,[j,lane,k,weight]))
    return max(candidates,key=lambda a:a[0])[1:]


def threshold(prob,y):
    correct = prob.argmax(1)==y
    for t in np.unique(prob.max(1)):
        take = prob.max(1)>=t
        if take.sum()>=10 and correct[take].mean()>=.95:
            return float(t)
    return 2.


def main():
    mode,seed,x,y = map(np.array,zip(*dataset()))
    tr,va = seed<2000,(seed>=2000)&(seed<3000)
    assert (tr.sum(),va.sum(),len(y)) == (240,120,726)
    scores,settings = {},{}
    for name in ['geometry','classical']:
        scores[name],settings[name] = rule(x,y,va,name=='classical')
    for loops in [1,3]:
        params = train(x[:,:,:6][tr],y[tr],loops)
        np.savez(OUT/f'loop{loops}.npz',*params)
        scores[f'loop{loops}'] = cell.forward(params,x[:,:,:6],loops)[0]
    prob = scores['loop3']
    t = threshold(prob[va],y[va])
    take = prob.max(1)>=t
    pred = {name:s.argmax(1) for name,s in scores.items()}
    with (OUT/'predictions.csv').open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['batch','seed','truth',*pred,'confidence','accepted'])
        w.writerows(zip(mode,seed,y,*pred.values(),prob.max(1),take.astype(int)))
    result = dict(settings=settings,threshold=t)
    for batch in ['regular','similar','twin']:
        mask = (seed>=3000)&(mode==batch)
        n = int(mask.sum())
        stats = result[batch] = dict(n=n,accepted=int(take[mask].sum()),
            wrong_accepted=int(((pred['loop3']!=y)&take&mask).sum()))
        draws = np.random.default_rng(42).integers(n,size=(10000,n))
        for name,a in pred.items():
            delta = (pred['loop3'][mask]==y[mask]).astype(int)-(a[mask]==y[mask])
            stats[name] = dict(groups=int((a[mask]==y[mask]).sum()),
                parts=int((P[a[mask]]==P[y[mask]]).sum()),
                gain95=np.round(np.percentile(delta[draws].mean(1),[2.5,97.5]),4).tolist()
                    if batch!='twin' else None)
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    main()
