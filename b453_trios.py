"""Zero-shot external position replay. Data stay local, only aggregate counts are exported."""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from b45_external import anonymize
from b45_dp import compose
from b452_grid import ROOT as REF,P
from b452_policy import RATIOS,report_actions
from b452_fit import load,stacked

ROOT = REF.parent/'trios'
PATH = Path('runs/b45/collective.zip')
URL = 'https://zenodo.org/records/1470446/files/data.zip?download=1'
SHA = '03a754d8e6d9084bd8944540189c65a20d63644063e127bf586feb5c4eacdfe0'
TAKE = np.r_[np.arange(5),np.arange(41,46),16,29]
CONDITIONS = ('recorded','stale','far','near','double')
PRIMARY = 'net_on_classical'


def release():
    return {f'd{d}':np.stack([np.random.default_rng([45301,d,j]).permutation(1080//d)<972//d
                             for j in range(12)]) for d in (1,2)}


def read(path,download):
    if not path.exists() and download:
        from urllib.request import urlopen
        with urlopen(URL,timeout=90) as f:
            data = f.read(70000000)
        if sha256(data).hexdigest()!=SHA:
            raise ValueError('External archive revision mismatch')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Incorrect Zenodo archive')
    with ZipFile(path) as z:
        files = sorted(k for k in z.namelist() if k.startswith('data/3AB/') and k.endswith('.txt'))
        assert len(files)==12
        for name in files:
            raw = np.loadtxt(BytesIO(z.read(name)))
            assert raw.shape==(54001,10)
            np.testing.assert_allclose(raw[:,0],np.arange(len(raw))/15,atol=.00051,rtol=0)
            xy = raw[:-1,[1,2,4,5,7,8]].reshape(-1,3,2)
            assert np.isfinite(xy).all() and (xy>0).all() and (xy<1).all()
            yield xy-.5


def windows(x,d,j):
    """Shuffle before sorting. The scoring map stays separate from anonymous inputs."""
    stream = x.reshape(-1,50*d,3,2)
    z,idx = anonymize(stream,np.random.default_rng([45302,d,j]))
    live = z[:,TAKE*d]
    entrance = idx[:,4*d].argsort(1)
    truth = np.take_along_axis(entrance,idx[:,41*d],axis=1)
    truth = (truth[:,None]==P).all(2).argmax(1)
    duplicate = (live[:,[4,10,11,5]]==np.roll(live[:,[4,10,11,5]],1,axis=2)).all(3).any((1,2))
    if d==2:
        return {'double':live},truth,duplicate
    rng = np.random.default_rng([45303,j])
    row = np.arange(len(live))
    slot = rng.integers(10,12,len(live))
    target = rng.integers(3,size=len(live))
    stale = live.copy()
    stale[row,slot] = z[row,TAKE[slot]-9]
    out = {'recorded':live,'stale':stale}
    for condition in ('far','near'):
        copy = live.copy()
        for k,col,i in zip(row,slot,target):
            p = live[k,col]
            for _ in range(5000):
                if condition=='far':
                    new = rng.uniform(-.5,.5,2)
                    if np.linalg.norm(p-new,axis=1).min()>.16:
                        break
                else:
                    angle = rng.uniform(-np.pi,np.pi)
                    new = p[i]+rng.uniform(.10,.18)*np.array([np.cos(angle),np.sin(angle)])
                    if abs(new).max()<=.5:
                        break
            else:
                raise ValueError('No replacement')
            copy[k,col,i] = new
            copy[k,col] = copy[k,col][np.lexsort((copy[k,col,:,1],copy[k,col,:,0]))]
        out[condition] = copy
    return out,truth,duplicate


def matching(a,b):
    return P[np.square(a[:,None]-b[:,P]).sum((2,3)).argmin(1)]


def encode(x):
    return (x[:,None]==P).all(2).argmax(1)


def infer(x,cfg,norm,meta):
    z = stacked(x,cfg)
    vals,choices = report_actions(z,norm,meta['dp_index'],meta['model_index'])
    ids = [4,10,11,5]
    vals['speed'] = encode(compose(*(matching(x[:,a],x[:,b]) for a,b in zip(ids,ids[1:]))))
    vals['endpoint'] = encode(matching(x[:,4],x[:,5]).argsort(1))
    vals['isotropic'] = z['raw']['dp'][:,2,RATIOS.index(1.)]
    return vals,choices['classical_choice']


def tally(methods,gate,y,duplicate,keep):
    x = {k:v[keep] for k,v in methods.items()}
    ref = y[keep]
    miss = {k:v!=ref for k,v in x.items()}
    now = miss[PRIMARY]
    out = dict(n=len(ref),coincident=int(duplicate[keep].sum()),
               gate=np.bincount(gate[keep],minlength=3).tolist(),
               every_reported_wrong=int(np.stack(list(miss.values())).all(0).sum()),
               errors={k:int(v.sum()) for k,v in miss.items()})
    for k in ('classical','speed','isotropic','model'):
        out[k+'_rescue'] = int((miss[k]&~now).sum())
        out[k+'_harm'] = int((~miss[k]&now).sum())
    tied = duplicate[keep]
    out['on_coincident'] = {k:int(m[tied].sum()) for k,m in miss.items()}
    return out


def sum_counts(items):
    result = {}
    for k in items[0]:
        v = [a[k] for a in items]
        if isinstance(v[0],dict):
            result[k] = sum_counts(v)
        elif isinstance(v[0],list):
            result[k] = np.array(v).sum(0).tolist()
        else:
            result[k] = sum(v)
    return result


def compare(rows,base,seed):
    n = rows[0]['n']
    delta = np.array([r['errors'][PRIMARY]-r['errors'][base] for r in rows])
    signs = np.array(list(product([-1,1],repeat=len(rows))))
    p = (abs(signs@delta)>=abs(delta.sum())).mean()
    boot = np.random.default_rng(seed).choice(delta,(20000,len(delta))).mean(1)
    return dict(method=PRIMARY,reference=base,difference=int(delta.sum()),
                per_trial=delta.tolist(),diff_pp=float(delta.mean()*100/n),
                ci95_pp=np.quantile(boot*100/n,[.025,.975]).tolist(),p=float(p),
                trial_wins=int((delta<0).sum()),trial_losses=int((delta>0).sum()))


def main(path,download):
    cfg,norm,meta = load()
    with np.load(ROOT/'design.npz') as f:
        masks = dict(f)
    for key,val in release().items():
        np.testing.assert_array_equal(masks[key],val)
    rows = {k:[] for k in CONDITIONS}
    full = {k:[] for k in CONDITIONS}
    for j,x in enumerate(read(path,download)):
        for d in (1,2):
            blocks,y,tied = windows(x,d,j)
            for condition,obs in blocks.items():
                outputs,gate = infer(obs,cfg,norm,meta)
                rows[condition].append(tally(outputs,gate,y,tied,masks[f'd{d}'][j]))
                full[condition].append(tally(outputs,gate,y,tied,np.ones(len(y),bool)))
        print('completed trial',j+1,flush=True)
    tests = [compare(rows['recorded'],name,45304+i) for i,name in enumerate(('classical','speed'))]
    prev = 0.
    for i,r in enumerate(sorted(tests,key=lambda v:v['p'])):
        prev = min(1.,max(prev,(2-i)*r['p']))
        r.update(holm=prev)
    data = dict(url=URL,sha256=SHA,tests=tests)
    for k in CONDITIONS:
        data[k] = dict(released=sum_counts(rows[k]),all=sum_counts(full[k]),trials=rows[k])
    print(tests)
    (ROOT/'results.json').write_text(json.dumps(data,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,default=PATH)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--design',action='store_true')
    args = parser.parse_args()
    if args.design:
        np.savez_compressed(ROOT/'design.npz',**release())
    else:
        main(args.archive,args.download)
