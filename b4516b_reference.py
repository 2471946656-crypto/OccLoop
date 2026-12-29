"""Separate finite residuals from hard violations by enumerating all flip sequences."""
import numpy as np
from b4516_reference import rejected,patterns,turning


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
    drops=np.full((count,2),99,int)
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

        pred=np.concatenate([w[:,:,:1],.5*(w[:,:,:-1]+w[:,:,1:]),w[:,:,-1:]],2)
        for dest in [0,1]:
            pick=parities==dest
            best=np.full((count,5),np.inf)
            minimum=bad[:,pick].min(1)
            best_energy=np.where(bad[:,pick]==minimum[:,None],energy[:,pick],np.inf)
            best[:,0]=best_energy.min(1)
            if lit:
                for j in range(4):
                    difference=pred[:,pick,:]-rates[:,j,use][:,None,:]
                    c=best_energy+2.*(difference*difference).mean(2)
                    best[:,j+1]=c.min(1)
            else:
                best[:,1:]=best[:,:1]
            lower=minimum<drops[:,dest]
            equal=minimum==drops[:,dest]
            out[lower,:,dest]=best[lower]
            out[equal,:,dest]=np.minimum(out[equal,:,dest],best[equal])
            drops[:,dest]=np.minimum(minimum,drops[:,dest])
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
    chosen=np.where(drops[:,0,None]==drops[:,1,None],np.argmin(out,axis=2),
                    (drops[:,0,None]>drops[:,1,None]).astype(int))
    assert (drops<99).all() and np.isfinite(out).all()
    out=np.stack([np.broadcast_to(drops[:,None,:],out.shape),out],-1)
    answers=np.stack([chosen[:,[0,0]],chosen[:,1:3],chosen[:,3:5],chosen[:,3:5],
                      chosen[:,3:5],np.repeat(final[:,None],2,1)],1)
    for m in [1,2]:
        answers[single==m,3:5]=m-1
        answers[feasible==m,4]=m-1
    return dict(axis=np.angle(line),query=addr,pairwise=adjacent,feasible=feasible,one=single,
                scores=out,answer=answers)
