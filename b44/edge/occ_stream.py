"""One job per lane, in order. Keep one instance per group of independent streams."""
import argparse
import json
from pathlib import Path
import numpy as np

from occ_edge import CONFIG, NAMES, ROOT, P, experts, extract_centers, item, logsum, logprob
from stream_features import NG, signals, mix


class OccLoopStream:
    """Causal B44.5 gate or traditional forgetting baseline. No feedback during inference."""

    def __init__(self,lanes=1,policy='memory'):
        if not isinstance(lanes,int) or lanes<1 or policy not in ('memory','forget_2'):
            raise ValueError('need a positive lane count and memory or forget_2')
        self.policy = policy
        self.n = lanes
        if policy=='memory':
            with np.load(ROOT/'history_weights.npz',allow_pickle=False) as f:
                self.layers = [(f['W'+str(i)],f['b'+str(i)]) for i in range(3)]
                self.mean,self.sd = f['mean'],f['sd']
                self.limit,self.temperature = f['limit'],f['temperature']
        self.reset()

    def reset(self):
        if self.policy=='memory':
            self.quick = np.zeros((self.n,len(NAMES),10),dtype='f')
            self.slow = np.zeros_like(self.quick)
            self.warm = np.zeros((self.n,1,1),dtype='f')
        else:
            self.trail = np.zeros((self.n,NG))

    def step_scores(self,z,valid):
        """All lanes advance one step. Invalid measurements never enter the next state."""
        valid = np.asarray(valid,dtype=bool)
        z = np.asarray(z,dtype=float)
        if z.shape!=(self.n,6,len(NAMES)) or valid.shape!=(self.n,):
            raise ValueError('pass one set of expert scores and one validity flag per lane')
        valid = valid & np.isfinite(z).all((1,2))
        z = np.where(valid[:,None,None],z,0.)
        p = np.exp(logprob(z/np.array(CONFIG['T'])))
        support = logprob(logsum(z[:,:,:NG],1))
        other = np.full((self.n,len(NAMES)-NG),np.log(.25/(len(NAMES)-NG)))
        base = np.column_stack([np.log(.75)+support,other])
        anchor = mix(p,np.exp(base)).argmax(1)
        if self.policy=='memory':
            now = signals(p[:,None],base[:,None])[:,0]
            h = np.broadcast_to(self.warm,(*now.shape[:2],1))
            x = np.concatenate([now,self.quick,self.slow,h],2)
            x = ((x-self.mean)/self.sd).clip(-5,5)
            for i,(w,b) in enumerate(self.layers):
                x = x@w+b
                if i<2:
                    x = x/(1+np.exp(-x))
            delta = self.limit*np.tanh(x[:,:,0]/self.limit)
            weights = np.exp(logprob(base+delta))
            score = mix(p,weights)
            prob = np.exp(logprob(np.log(score.clip(min=1.e-60))/self.temperature))
        else:
            post = np.exp(logprob(support+self.trail))
            lw = np.column_stack([np.log(.75)+np.log(post.clip(min=1.e-60)),other])
            weights = np.exp(lw)
            score = prob = mix(p,weights)
        result = dict(valid=valid,initial=np.where(valid,anchor,-1),
                      class_id=np.where(valid,score.argmax(1),-1),
                      prob=np.where(valid[:,None],prob,np.nan),
                      weights=np.where(valid[:,None],weights,np.nan))
        if self.policy=='memory':
            keep = valid[:,None,None]
            self.quick = np.where(keep,.4*now+.6*self.quick,self.quick)
            self.slow = np.where(keep,.065*now+.935*self.slow,self.slow)
            self.warm = np.where(keep,.065+.935*self.warm,self.warm)
        else:
            evidence = (support-support.max(1,keepdims=True)).clip(-4.,0.)
            self.trail = np.where(valid[:,None],.98*(self.trail+evidence),self.trail)
        return result

    def step(self,centers):
        c = item(centers)
        if len(c)!=self.n:
            raise ValueError('the batch must have one job per independent lane')
        ok = np.isfinite(c).all((1,2,3))
        safe = np.where(ok[:,None,None,None],c,0.)
        z = np.concatenate([experts(safe[i:i+80]) for i in range(0,self.n,80)])
        return self.step_scores(z,ok)

    def predict(self,centers):
        if self.n!=1 or np.shape(centers)!=(12,3,2):
            raise ValueError('predict expects a single lane and a single 12 by 3 by 2 job')
        out = self.step(centers)
        if not out['valid'][0]:
            return dict(valid=False,class_id=-1,reason='incomplete measurement')
        k = int(out['class_id'][0])
        return dict(valid=True,policy=self.policy,class_id=k,exit_to_entry=(P[k]+1).tolist(),
                    initial_class=int(out['initial'][0]),changed=bool(k!=out['initial'][0]),
                    score=float(out['prob'][0,k]),distribution=out['prob'][0].tolist(),
                    weights=dict(zip(NAMES,out['weights'][0].tolist())))

    def frames(self,images,hom):
        return self.predict(extract_centers(images,hom))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('inputs',nargs='*',type=Path,default=[ROOT/'sample.npz'])
    cli.add_argument('--policy',choices=['memory','forget_2'],default='memory')
    args = cli.parse_args()
    model = OccLoopStream(policy=args.policy)
    for path in args.inputs:
        with np.load(path,allow_pickle=False) as f:
            if 'centers' in f:
                result = model.predict(f['centers'])
            else:
                result = model.frames(f['frames'],f['hom'])
        print(json.dumps(result,allow_nan=False))
