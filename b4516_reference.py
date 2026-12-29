"""Independent exhaustive path costs and difference-bound test. NumPy only."""
from itertools import product
from functools import lru_cache
import numpy as np


@lru_cache(None)
def rejected(t,d=25):
    possible=[]
    for candidates in product([False,True],repeat=len(t)-2):
        skipped=[x for x,bad in zip(t[1:-1],candidates) if bad]
        if not skipped or max(skipped)-min(skipped)<d:
            possible.append(np.flatnonzero(~np.array([False,*candidates,False])))
    return possible


@lru_cache(None)
def patterns(n):
    table=np.array(list(product([1.,-1.],repeat=n)))
    return table,(table<0).sum(1)%2


def turning(angle,t,sign,alpha=.12):
    """A peak in sign*angle must occur at a retained sample. Bound its possible time
    from below by all observed increases and from above by all decreases.
    """
    i,j=np.triu_indices(len(t),1)
    d=sign*(angle[:,j]-angle[:,i])
    start=np.where(d>(2*alpha),t[i]+(d-(2*alpha))/1.7,-np.inf).max(1)
    end=np.where(d<-(2*alpha),t[j]+(d+(2*alpha))/1.7,np.inf).min(1)
    return ((t>=start[:,None]-1.e-10)&(t<=end[:,None]+1.e-10)).any(1)


def brute(center,raw,grid,lit,alpha=.12,d=25):
    """Explicitly enumerate parity sequences and all omitted subsets, no Viterbi recurrence."""
    x=center[:,:,1]-center[:,:,0]
    count=len(x)
    line=x[...,0]+1j*x[...,1]
    k=grid.index(0)
    past=None
    if k:
        slope=np.angle((line[:,1:k+1]/line[:,:k])**2)*2
        past=np.clip(np.median(slope,axis=1),-1.7,1.7)
    z=line[:,k:]
    t=tuple(grid[k:])
    addr=abs(raw[:,k+1:,8]).argmax(1)+k+1
    measured=raw[:,:,8]
    robust=np.median(raw[:,:,:8],2)
    sign=np.ones_like(robust)
    sign[np.arange(count),addr]=-1
    rates=np.stack([robust,robust*sign,measured,measured*sign],1)[:,:,k:]
    out=np.full((count,5,2),np.inf)
    single=np.zeros(count,'u1')
    feasible=single.copy()
    adjacent=single.copy()
    for use in rejected(t,d):
        s=np.asarray(t)[use]/200.
        dt=np.diff(s)
        flips,parities=patterns(len(s)-1)
        ratio=z[:,use[1:]]/z[:,use[:-1]]
        angle=np.angle(ratio[:,None,:]*flips[None])
        bad=(np.abs(angle)>1.7*dt+(2*alpha)+1.e-11).sum(-1)
        w=angle/dt
        energy=(w*w*dt).sum(2)+.32*((np.diff(w,axis=2)**2)/(dt[:-1]+dt[1:])).sum(2)
        if past is not None:
            energy+=.32*(w[:,:,0]-past[:,None])**2/(.25+dt[0])
        energy+=bad*1.e12
        pred=np.concatenate([w[:,:,:1],.5*(w[:,:,:-1]+w[:,:,1:]),w[:,:,-1:]],2)
        for dest in [0,1]:
            pick=parities==dest
            best=np.full((count,5),np.inf)
            best[:,0]=energy[:,pick].min(1)
            if lit:
                for j in range(4):
                    difference=pred[:,pick,:]-rates[:,j,use][:,None,:]
                    c=energy[:,pick]+2.*(difference*difference).mean(2)
                    best[:,j+1]=c.min(1)
            else:
                best[:,1:]=best[:,:1]
            out[:,:,dest]=np.minimum(out[:,:,dest],best)
        a,b=np.nonzero(bad==0)
        if not len(a):
            continue
        flag=(1<<parities[b]).astype('u1')
        np.bitwise_or.at(adjacent,a,flag)
        p=np.column_stack([np.zeros(len(a)),np.cumsum(angle[a,b],axis=1)])
        i,j=np.triu_indices(len(s),1)
        ok=(abs(p[:,j]-p[:,i])<=(2*alpha)+1.7*(s[j]-s[i])+1.e-10).all(1)
        np.bitwise_or.at(feasible,a[ok],flag[ok])
        voter=ok&(turning(p,s,1,alpha)|turning(p,s,-1,alpha))
        np.bitwise_or.at(single,a[voter],flag[voter])
    vote=[]
    for group in (0,1,2):
        ids=[0,*range(group+1,len(t)-1,3),len(t)-1]
        route=np.sign((z[:,ids[1:]]*np.conj(z[:,ids[:-1]])).real).prod(1)
        vote.append(route<0)
    final=np.stack(vote,1).sum(1)>=2
    chosen=np.argmin(out,axis=2)
    answers=np.stack([chosen[:,[0,0]],chosen[:,1:3],chosen[:,3:5],chosen[:,3:5],
                      chosen[:,3:5],np.repeat(final[:,None],2,1)],1)
    for m in [1,2]:
        answers[single==m,3:5]=m-1
        answers[feasible==m,4]=m-1
    return dict(axis=np.angle(line),query=addr,pairwise=adjacent,feasible=feasible,one=single,
                scores=out,answer=answers)
