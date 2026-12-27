"""Streaming B12 policy. No event, branch, future or identity inputs."""
import numpy as np
from b07 import soft, P

DEFAULT = dict(jump=.82, strength=.70, q=3.7, r=3.0)


def center(a):
    return (a-a.mean(1,keepdims=True))/10


def mse(a):
    return np.mean(a*a,axis=(-2,-1))


def assign(ref,obs,bias):
    cost = ((obs[:,P]-10*bias[:,P]-ref[:,None])**2).sum((-1,-2))
    best = np.sort(cost)[:,:2]
    return cost.argmin(1),np.log1p(best[:,1]-best[:,0]),np.sqrt(best[:,0]/9)


class Router:
    """Causal version of B11, with B09 bank, step filter and ablation controls."""
    keys = ('level','speed','hidden','loss','last','pred')

    def __init__(self,n,kind):
        self.mix = kind in ('adaptive','fixed','analytic')
        if self.mix:
            self.keys = self.keys+('level_step','branch','regret')
            self.level_step = np.zeros((n,3,3))
            self.branch = self.level_step.copy()
            self.regret = np.zeros(n)
        self.mode = kind
        kind = 'rnn' if kind in ('adaptive','fixed') else 'six' if kind=='analytic' else kind
        self.kind = kind
        self.level = np.zeros((n,6,3,3))
        self.speed = np.zeros_like(self.level)
        self.hidden = np.zeros((n,8))
        self.loss = np.zeros((n,6))
        self.last = np.zeros_like(self.level)
        self.pred = np.zeros((n,3,3))
        self.rate,self.beta,self.reset = [np.array(a)[None,:,None,None] for a in
            ([.2,0,.7,.35,.12,.45],[.08,0,0,.15,0,0],[1.25,np.inf,100,.65,100,.7])]
        if kind=='step':
            self.rate[0,0],self.beta[0,0],self.reset[0,0] = .25,0,.9
        if kind in ('rnn','no_state'):
            with np.load('b11/weights1.npz') as f:
                self.w,self.u,self.o = f.values()
            if kind=='no_state':
                self.u *= 0

    def save(self,other,mask):
        for key in self.keys:
            getattr(self,key)[mask] = getattr(other,key)[mask]

    def advance(self,x):
        old = self.level+self.speed
        delta = x[:,None]-old
        err = mse(delta)
        jump = err[:,:,None,None]>self.reset
        self.level = old+np.where(jump,.85,self.rate)*delta
        self.speed = np.where(jump,0,.85*self.speed+self.beta*delta)
        expert = self.level+self.speed
        if self.kind=='step':
            self.pred = expert[:,0]
            return
        if self.kind in ('rnn','no_state'):
            align = (delta*self.last).mean((2,3))
            z = np.column_stack([np.log1p(err),np.tanh(align),np.ones(len(x))])
            self.hidden = np.tanh(z@self.w+self.hidden@self.u)
            a = soft(self.hidden@self.o)
            self.last = delta
        else:
            self.loss = .65*self.loss+err
            size = 4 if self.kind=='four' else 6
            a = soft(-4*self.loss[:,:size])
        self.pred = (expert[:,:a.shape[1]]*a[:,:,None,None]).sum(1)
        if self.mix:
            # Predict first, score against arriving observation, update for next step.
            d = x-self.level_step
            err_step = mse(d)
            diff = np.minimum(err_step,1)-np.minimum(mse(x-self.branch),1)
            self.regret = .85*self.regret+diff
            weight = .5 if self.mode=='fixed' else (1/(1+np.exp(-4*self.regret)))[:,None,None]
            self.level_step += np.where(err_step>.9,.85,.25)[:,None,None]*d
            self.branch = self.pred.copy()
            self.pred = weight*self.branch+(1-weight)*self.level_step


def fuse(ref,top,read_second,q):
    # Invoke callback only on queried rows, after action selection.
    y = top.copy()
    idx = np.flatnonzero(q)
    if idx.size:
        second = read_second(idx)
        pair = np.stack([top[idx],second],1)
        avg = pair.mean(1)
        diff = np.abs(top[idx]-second).max(2)
        i = np.flatnonzero(diff.max(1)>12)
        lanes = diff[i].argmax(1)
        choices = pair[i,:,lanes]
        rem = avg[i].sum(1)-avg[i,lanes]-ref[idx[i]].sum(1)
        best = ((choices+rem[:,None])**2).sum(2).argmin(1)
        avg[i,lanes] = choices[np.arange(len(i)),best]
        y[idx] = avg
    return y


def quota(value,threshold,left,slots):
    force = (left==slots)|(left==0)
    return (left>0)&((left==slots)|(value>=threshold)),force


def stream(ref,top,read_second,kind='rnn',feedback='qwr',params=DEFAULT):
    """Vectorize independent streams. Event detector remains live during ablation."""
    n,T = top.shape[:2]
    net,saved = Router(n,kind),Router(n,kind)
    age = np.zeros(n,int)
    axis = np.zeros((n,3,3))
    candidate = np.zeros_like(axis)
    history = []
    th = params['jump']
    for t in range(T):
        slots = 10-t%10
        if slots==10:
            budget,quota_left = np.full(n,5),np.full(n,8)
        a,b = ref[:,t],top[:,t]
        pred = net.pred.copy()
        _,pre_gap,pre_fit = assign(a,b,pred)
        pre_change = mse(center(b)-pred)>th
        # A lane-specific reflection may shift the RGB sum even without a jump.
        glare = np.abs(b.mean(1)-a.mean(1)).max(1)
        query_score = pre_gap-1.6*(glare>4)
        if 'q' in feedback:
            query_score -= 1.5*(pre_change|(age==1))
        q,fq = quota(-query_score,-params['q'],budget,slots)
        budget -= q
        y = fuse(a,b,lambda idx:read_second(t,idx),q)
        x = center(y)
        trusted = np.abs(y.mean(1)-a.mean(1)).max(1)<5
        change = mse(x-pred)
        original = saved.pred.copy()
        back = (age>0)&trusted&(mse(x-original)+.16<change)&(
            ((x-candidate)*axis).mean((1,2))<-.32*mse(axis))
        commit = (age==1)&~back&trusted&(mse(x-candidate)<mse(x-original))
        new = (age==0)&trusted&(change>th)&(t>=3)
        # Immediate acceptance is independent of the later write operation.
        label,gap,fit = assign(a,y,pred)
        confidence = gap.copy()
        if 'r' in feedback:
            confidence -= 3.2*(new|back|~trusted)+1.2*(fit>6)
        keep,fk = quota(confidence,params['r'],quota_left,slots)
        quota_left -= keep
        saved.save(net,new)
        candidate[new] = x[new]
        axis[new] = x[new]-pred[new]
        if 'w' in feedback:
            net.save(saved,back)
            # Withhold large unconfirmed errors from the long-term estimator.
            # The fast candidate can serve the next prediction in the meantime.
            hold = ~trusted|new
            frozen = {k:getattr(net,k)[hold].copy() for k in net.keys}
            correction = np.where(commit[:,None,None],.5*(x+candidate),x)
            net.advance(correction)
            for k,v in frozen.items():
                getattr(net,k)[hold] = v
            net.pred[new] = pred[new]+params['strength']*(x[new]-pred[new])
            net.pred[commit] = .5*(net.pred[commit]+correction[commit])
        else:
            net.advance(x)
        stage = np.select([new,back,commit,age>0],[1,3,2,4],0)
        age = np.where(new,1,np.where((age>0)&(age<7)&~back,age+1,0))
        history.append((q,keep,label,stage,trusted,fq,fk,gap,fit,change,pred))
    return {k:np.stack(v,1) for k,v in zip(
        ['query','release','pred','state','trusted','forced_q','forced_k','gap','fit','innovation','forecast'],
        zip(*history))}
