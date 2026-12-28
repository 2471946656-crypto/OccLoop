"""B44.4 research runtime. No torch, simulator, training cache or network access."""
from pathlib import Path
from math import log
import argparse
import json
import numpy as np

from kernels import (CONFIG, BANK, NAMES, P, FIRST, SECOND, EXIT, BUNDLE, smooth, prior, tracks,
                     nuisance, representation, combine, logsum, logprob)

ROOT = Path(__file__).resolve().parent


def dp(z,a,b):
    # Same cost as the two-step dynamic program. At n=3 enumerating 216 assignments is small.
    v0 = 10*(z[:,4]-z[:,3])[:,None]
    v1 = 10*(z[:,6]-z[:,5])[:,EXIT]
    u,v = a[:,FIRST],b[:,SECOND]
    left = (u-z[:,4,None])/.575
    mid = (v-u)/.25
    right = (z[:,5][:,EXIT]-v)/.575
    def loss(x,h):
        return (x*x).sum((2,3))*(2/h)
    energy = loss(left-v0,.675)+loss(mid-left,.825)+loss(right-mid,.825)+loss(v1-right,.675)
    return energy.reshape(-1,6,36).min(2)


def template(raw,scale,lateral,mode):
    z = prior(raw,scale,lateral)
    shared = logsum(z[:,BUNDLE].sum(2),-1)-log(z.shape[-1])
    if mode=='mixed':
        independent = (logsum(z,-1)-log(z.shape[-1]))[:,BUNDLE].sum(2)
        scores = np.logaddexp(shared,independent)-log(2.)
    else:
        scores = shared
    scores = scores.reshape(-1,6,36)
    return scores.max(2) if mode=='hard' else logsum(scores,2)


def experts(c):
    tr,raw = tracks(c)
    joint = [logsum(nuisance(tr,cfg).reshape(-1,6,36),2) for cfg in BANK.values()]
    ext,a,b = c[:,:10],c[:,10],c[:,11]
    legacy = [template(raw,.65,4.,'hard'),template(raw,.65,4.,'soft'),
              template(raw,.45,8.,'mixed'),template(raw,1.,1.,'mixed'),
              -dp(ext,a,b),-dp(smooth(ext),a,b)]
    return np.stack(joint+legacy,2)


def item(centers):
    c = np.asarray(centers,dtype=np.float64)
    if c.ndim==3:
        c = c[None]
    if c.ndim!=4 or c.shape[1:]!=(12,3,2) or len(c)==0:
        raise ValueError('expected (12,3,2) or (batch,12,3,2)')
    return c


class OccLoop:
    """The first 10 center frames are ordered by x. The two inner frames are anonymous."""

    def __init__(self,policy='learned'):
        if policy not in ('learned','physical'):
            raise ValueError('policy must be learned or physical')
        self.policy = policy
        self.layers = []
        if policy=='physical':
            return
        with np.load(ROOT/'weights.npz',allow_pickle=False) as f:
            self.layers = [(f['W'+str(i)],f['b'+str(i)]) for i in range(3)]
        self.mean = np.array(CONFIG['mean'])
        self.sd = np.array(CONFIG['sd'])

    def _batch(self,c):
        z = experts(c)
        x,baseline,lp = representation(z,CONFIG)
        if self.policy=='physical':
            log_w = baseline
            temperature = 1.
        else:
            x = ((x-self.mean)/self.sd).clip(-4,4).astype('f')
            for i,(w,b) in enumerate(self.layers):
                x = x@w+b
                if i<2:
                    x = x/(1+np.exp(-x))
            log_w = baseline+x
            temperature = CONFIG['temperature']
        raw = combine(log_w,lp)
        p = np.exp(logprob(raw/temperature))
        votes = z.argmax(1)
        initial = votes[:,CONFIG['anchor']]
        return dict(class_id=raw.argmax(1),initial=initial,prob=p,weights=np.exp(logprob(log_w)),
                    unanimous=(votes==initial[:,None]).all(1))

    def batch(self,centers):
        c = item(centers)
        ok = np.isfinite(c).all((1,2,3))
        safe = np.where(ok[:,None,None,None],c,0.)
        parts = [self._batch(safe[i:i+96]) for i in range(0,len(c),96)]
        result = {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
        for k in ['class_id','initial']:
            result[k][~ok] = -1
        for k in ['prob','weights']:
            result[k][~ok] = np.nan
        result['unanimous'][~ok] = False
        result['valid'] = ok
        return result

    def predict(self,centers):
        if np.shape(centers)!=(12,3,2):
            raise ValueError('predict expects a single 12 by 3 by 2 bundle')
        out = self.batch(centers)
        if not out['valid'][0]:
            return dict(valid=False,class_id=-1,reason='incomplete measurement')
        k = int(out['class_id'][0])
        return dict(valid=True,policy=self.policy,class_id=k,exit_to_entry=(P[k]+1).tolist(),
                    initial_class=int(out['initial'][0]),changed=bool(k!=out['initial'][0]),
                    unanimous=bool(out['unanimous'][0]),score=float(out['prob'][0,k]),
                    distribution=out['prob'][0].tolist(),weights=dict(zip(NAMES,out['weights'][0].tolist())))

    def frames(self,images,hom):
        return self.predict(extract_centers(images,hom))


def extract_centers(images,hom):
    from perception import extract, fill
    images = np.asarray(images)
    hom = np.asarray(hom,dtype=np.float64)
    if images.shape!=(12,2,120,160) or images.dtype!=np.uint8:
        raise ValueError('expected exactly 12 pairs of grayscale uint8 images of 120 by 160')
    if hom.shape!=(2,3,3) or not np.isfinite(hom).all() or (abs(np.linalg.det(hom))<1e-12).any():
        raise ValueError('need two finite, invertible plane-to-image matrices')
    centers,_ = extract(images,hom,3)
    return fill(centers,images,hom)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('input',nargs='?',type=Path,default=ROOT/'sample.npz')
    cli.add_argument('--policy',choices=['learned','physical'],default='learned')
    args = cli.parse_args()
    model = OccLoop(args.policy)
    with np.load(args.input,allow_pickle=False) as f:
        if 'centers' in f:
            result = model.predict(f['centers'])
        else:
            result = model.frames(f['frames'],f['hom'])
    print(json.dumps(result,indent=2,allow_nan=False))
