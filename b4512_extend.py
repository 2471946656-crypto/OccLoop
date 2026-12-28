"""Find primal motions or separating vectors. Integer tests decide every status."""
import numpy as np
from b4512_history_verify import TICKS,ROOT,prepare,check_negative,check_positive


def norm(x):
    return np.hypot(x[...,0],x[...,1])


def residual(x,r):
    """Gradient of half the squared distance to a Euclidean disk."""
    d = norm(x)
    return x*(1.-r/np.maximum(d,r)).clip(min=0.)[...,None]


def find(ys,dt):
    """Search in small batches. Slack helps locate interior points only."""
    status = np.zeros(len(ys),'i1')
    witness = np.zeros_like(ys)
    speed = .16*dt/4.
    for slack,steps in [(1.e-6,2000),(1.e-9,6000),(1.e-12,12000)]:
        ids = np.flatnonzero(status==0)
        if not len(ids):
            break
        prev = x = ys[ids]
        for n in range(steps):
            y = ys[ids]
            dy = np.diff(x,axis=1)
            u = residual(dy,speed-slack)
            if n%8==0 or n==steps-1:
                candidate = (norm(x-y).max(1)<.020)&((norm(dy)-speed).max(1)<0)
                for j in np.flatnonzero(candidate):
                    if check_positive(y[j],dt,x[j]):
                        status[ids[j]] = 1
                        witness[ids[j]] = x[j]
                # Telescoping inequality. Normalize only for the witness search.
                unit = u/np.maximum(1.e-24,norm(u).max(1))[:,None,None]
                zeros = np.zeros_like(unit[:,:1])
                diff = np.diff(np.concatenate([zeros,unit,zeros],axis=1),axis=1)
                lhs = (unit*np.diff(y,axis=1)).sum((1,2))
                rhs = .020*norm(diff).sum(1)+(speed*norm(unit)).sum(1)
                for j in np.flatnonzero(lhs>rhs):
                    if check_negative(y[j],dt,unit[j]):
                        if status[ids[j]]==1:
                            raise ArithmeticError('Conflicting certificates')
                        status[ids[j]] = -1
                        witness[ids[j],:-1] = unit[j]
                keep = status[ids]==0
                if not keep.any():
                    break
                ids,x,prev,u,y = ids[keep],x[keep],prev[keep],u[keep],y[keep]
            grad = residual(x-y,.020-slack)
            grad[:,:-1] -= u
            grad[:,1:] += u
            # ||D|| <= 2 for first differences. Gradient Lipschitz constant <= 5.
            nxt = x-.2*grad
            x,prev = nxt+(n/(n+3))*(nxt-prev),nxt
    return status,witness


if __name__=='__main__':
    paths,index,record,counts = prepare()
    status = np.zeros(paths.shape[:2],'i1')
    proof = np.zeros_like(paths)
    for skip in range(3):
        dt = np.diff(np.delete(TICKS,5+skip))
        matched = np.flatnonzero(index[:,1]//8==skip)
        for lo in range(0,len(matched),512):
            subset = matched[lo:lo+512]
            tag,solution = find(paths[subset].reshape(-1,8,2),dt)
            status[subset] = tag.reshape(-1,2)
            proof[subset] = solution.reshape(-1,2,8,2)
    print(counts,len(paths),int((status==0).sum()))
    np.savez_compressed(ROOT/'history.npz',index=index,record=record,status=status,witness=proof)
