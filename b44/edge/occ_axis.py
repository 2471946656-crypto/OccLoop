"""B44-DP. Compare a suggested assignment with the anisotropic DP before overriding it."""
import argparse
import json
from pathlib import Path
import numpy as np

from occ_edge import ROOT,P,NAMES,dp,smooth,experts,item,extract_centers
from axis_features import moments,advance,prepare,rows,compare_inputs,symmetric,decide

CANDIDATES = [*NAMES,'anisodp']


def axis_dp(c):
    factor = np.array([1.,np.sqrt(3.)])
    return -dp(smooth(c[:,:10])*factor,c[:,10]*factor,c[:,11]*factor)


def evidence(c):
    """Scores and unordered measurements only. No history or ground truth."""
    c = item(c)
    ok = np.isfinite(c).all((1,2,3))
    safe = np.where(ok[:,None,None,None],c,0.)
    parts = []
    for i in range(0,len(safe),80):
        a = safe[i:i+80]
        parts.append(np.concatenate([experts(a),axis_dp(a)[...,None]],2))
    return np.concatenate(parts),moments(safe),ok


class OccLoopAxis:
    def __init__(self,lanes=1):
        if not isinstance(lanes,int) or lanes<1:
            raise ValueError('lanes must be a positive integer')
        self.lanes = lanes
        with np.load(ROOT/'axis_weights.npz',allow_pickle=False) as f:
            self.layers = [(f['W'+str(i)],f['b'+str(i)]) for i in range(3)]
            self.mean,self.sd,self.k = f['mean'],f['sd'],int(f['k'])
            self.temperature = f['temperature']
        self.reset()

    def reset(self):
        self.state = np.zeros((self.lanes,33),dtype='f')

    def _activation(self,h):
        for i,(w,b) in enumerate(self.layers):
            h = h@w+b
            if i<2:
                h = h/(1+np.exp(-h))
        z = np.exp(h-h.max(-1,keepdims=True))
        return z/z.sum(-1,keepdims=True)

    def step_scores(self,z,mom,valid):
        z = np.asarray(z,dtype='d')
        mom = np.asarray(mom,dtype='f')
        ok = np.asarray(valid,dtype=bool)
        if z.shape!=(self.lanes,6,17) or mom.shape!=(self.lanes,16) or ok.shape!=(self.lanes,):
            raise ValueError('one score matrix and one moment vector per lane required')
        ok = ok&np.isfinite(z).all((1,2))&np.isfinite(mom).all(1)
        z = np.where(ok[:,None,None],z,0.)
        mom = np.where(ok[:,None],mom,0.)
        x,available,anchor = prepare(z,self.temperature)
        h = rows(x,mom,self.state,'axis')
        normalized = ((h-self.mean)/self.sd).clip(-5,5)
        a,b = compare_inputs(normalized,anchor,self.k)
        prob = symmetric(self._activation(a),self._activation(b))
        pred = decide(prob[:,:,2]-prob[:,:,0],available,anchor)
        self.state = advance(self.state,mom,ok)
        return dict(valid=ok,class_id=np.where(ok,pred,-1),initial=np.where(ok,anchor,-1),
                    offers=ok[:,None]&available,votes=np.where(ok[:,None],z.argmax(1),-1),
                    outcomes=np.where(ok[:,None,None],prob,np.nan))

    def step(self,centers):
        return self.step_scores(*evidence(centers))

    def predict(self,centers):
        if self.lanes!=1 or np.shape(centers)!=(12,3,2):
            raise ValueError('predict expects one lane and one 12 by 3 by 2 job')
        d = self.step(centers)
        if not d['valid'][0]:
            return dict(valid=False,class_id=-1,reason='incomplete measurement')
        final = int(d['class_id'][0])
        first = int(d['initial'][0])
        alternatives = []
        for k in np.flatnonzero(d['offers'][0]):
            if k==first:
                continue
            harm,both,rescue = d['outcomes'][0,k]
            alternatives.append(dict(class_id=int(k),rescue=float(rescue),harm=float(harm),
                                     both_wrong=float(both),gain=float(rescue-harm)))
        return dict(valid=True,policy='axis',class_id=final,exit_to_entry=(P[final]+1).tolist(),
                    initial_class=first,changed=final!=first,alternatives=alternatives,
                    votes=dict(zip(CANDIDATES,d['votes'][0].tolist())))

    def frames(self,images,hom):
        return self.predict(extract_centers(images,hom))


def only_dp(centers):
    if np.shape(centers)!=(12,3,2):
        raise ValueError('only_dp expects one 12 by 3 by 2 job')
    if not np.isfinite(centers).all():
        return dict(valid=False,class_id=-1,reason='incomplete measurement')
    k = int(axis_dp(item(centers)).argmax(1)[0])
    return dict(valid=True,policy='anisodp',class_id=k,exit_to_entry=(P[k]+1).tolist())


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('inputs',nargs='*',type=Path,default=[ROOT/'sample.npz'])
    cli.add_argument('--policy',choices=['axis','anisodp'],default='axis')
    args = cli.parse_args()
    model = OccLoopAxis() if args.policy=='axis' else None
    for path in args.inputs:
        with np.load(path,allow_pickle=False) as f:
            c = f['centers'] if 'centers' in f else extract_centers(f['frames'],f['hom'])
        print(json.dumps(model.predict(c) if model else only_dp(c),allow_nan=False))
