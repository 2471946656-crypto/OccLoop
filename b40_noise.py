"""Nested sensor draws and an exact two-window specialization of B33 acceleration DP."""
from b40_bank import TRAIN,CAL,TEST,ROOT,Path,np
from b39_dp import GRID,PERM,INV,REL,combinations,json
from b39_train import features

P,R = 4,16


def two(z,a,b,i,j):
    # s, t are the index permutations in the first and second images, u at exit.
    start,x,y,end = [z[:,idx] for idx in (3,4,5,6)]
    l,m,r = GRID[i]+.2,GRID[j]-GRID[i],1.2-GRID[j]
    va = (a[:,PERM]-x[:,None])/l
    vb = (b[:,None]-a[:,PERM])/m
    vc = (y[:,PERM]-b[:,None])/r
    def penalty(v,w,factor):
        return ((v-w)**2).sum((-1,-2))*factor
    cost0 = penalty(va,10*(x-start)[:,None],2/(.1+l))
    # Middle-frame order at a. At b the incoming slope already uses b order.
    prev = (a[:,None]-x[:,PERM])/l
    nxt = (b[:,PERM]-a[:,None])/m
    c1 = penalty(prev[:,:,None],nxt[:,None],2/(l+m))
    c2 = penalty(vb[:,:,None],vc[:,None],2/(m+r))
    c3 = penalty((y[:,None]-b[:,PERM])/r,10*(end-y)[:,None],2/(r+.1))
    s = np.arange(6)
    partial = cost0[:,:,None]+c1[:,INV[:,None],REL]
    best = np.full((len(z),6),np.inf)
    for t in s:
        score = (partial[:,:,t,None]+c2[:,REL[t,:,None],REL[t]]).min(1)
        best = np.minimum(best,score+c3[:,REL[:,t]])
    return best[:,INV]


def read(j):
    path = ROOT if j in TEST else Path('b39')
    with np.load(path/f'run{j}.npz') as f:
        return f['observed'][...,:2].mean(2).astype(float),f['centers'],f['label'],f['seed']


def draws(j,x):
    rng = np.random.default_rng(40000000+j)
    sigma = rng.uniform(.012,.036,(len(x),P,1,1,1))
    drift = rng.uniform(-.055,.055,(len(x),P,1,1,2))
    # All nine ticks in the first replicate used only for calibration grid.
    grid = x[:,None]+sigma*rng.normal(size=(len(x),P,9,3,2))+drift*GRID[None,None,:,None,None]
    future = x[:,None,None,[5,6]]+sigma[:,:,None]*rng.normal(size=(len(x),P,R,2,3,2))
    future += drift[:,:,None]*GRID[None,None,None,[5,6],None,None]
    future[:,:,0] = grid[:,:,[5,6]]
    return grid,future,sigma,drift


def generate(j):
    z,x,y,seeds = read(j)
    grid,future,sigma,drift = draws(j,x)
    pilot = grid[:,:,3]
    f = features(np.repeat(z[:,:5],P,0),pilot.reshape(-1,3,2),3)[1].reshape(len(z),P,-1)
    a = np.repeat(pilot.reshape(-1,3,2),R,0)
    zz = np.repeat(z,P*R,0)
    pred = []
    for k in (5,6):
        b = future[:,:,:,k-5].reshape(-1,3,2)
        result = [two(zz[n:n+512],a[n:n+512],b[n:n+512],3,k).argmin(1) for n in range(0,len(a),512)]
        pred.append(np.concatenate(result).reshape(len(z),P,R))
    # Seeds and exact generator reproduce future measurements. Store all predictions.
    np.savez_compressed(ROOT/f'noise{j}.npz',seed=seeds,truth=y,pilot=pilot,features=f,
                        sigma=sigma.squeeze(),drift=drift.squeeze(),pred=np.stack(pred,-1).astype('i1'))


def grid_search():
    counts = {p:0 for p in combinations(range(9),2)}
    for j in CAL:
        z,x,y,_ = read(j)
        grid = draws(j,x)[0].reshape(-1,9,3,2)
        zz = np.repeat(z,P,0)
        for i,k in counts:
            pred = two(zz,grid[:,i],grid[:,k],i,k).argmin(1)
            counts[i,k] += int((pred!=np.repeat(y,P)).sum())
    rows = sorted((v,p) for p,v in counts.items())
    print(rows[:4],flush=True)
    (ROOT/'grid.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    grid_search()
    for j in (*TRAIN,*CAL,*TEST):
        generate(j)
        if j%8==7:
            print(j,flush=True)
