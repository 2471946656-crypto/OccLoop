"""Active single-crop recovery. All exit crops are stored for offline policy evaluation."""
from pathlib import Path
import numpy as np
import csv
import json
import cell
from b06_run import P, features
from b061 import robust

ROOT = Path("b07")
OWNER = P.argsort(1)
MASK = np.eye(3)[OWNER]


def sample(seed):
    g = np.random.default_rng(seed)
    y = g.integers(6)
    x = g.uniform(-6,6,3)
    c = [209,87,59]+g.uniform(-2,2,(3,3))
    d = g.uniform(-15,15,3)+g.normal(0,2.3,(3,3))
    d[g.integers(3)] += g.uniform(-16,16,3)
    a = np.column_stack([x,np.arange(3)*21,c])
    b = np.column_stack([x+g.uniform(-3.8,3.8,3),np.arange(3)[P[y]]*21,c+d])
    # Continuous random surface relief with heterogeneous contrast, registered.
    ref = 128+g.normal(size=(3,4,4))*g.uniform(1,10,(3,1,1))
    obs = ref[OWNER[y]]+g.normal(size=ref.shape)*(16 if seed>=50000 else 8)
    return a.round(),b[OWNER[y]].round(),ref.round(),obs.round(),y


def data(start):
    path = ROOT/f'{start}.npz'
    if not path.exists():
        n = 1000 if start==20000 else 3000
        arrays = map(np.array,zip(*(sample(i) for i in range(start,start+n))))
        np.savez_compressed(path,**dict(zip(['entry','exit','ref','crops','truth'],arrays)))
    with np.load(path) as f:
        a,b,r,o,y = f.values()
    return np.stack([features(i,j) for i,j in zip(a,b)]),r,o,y


def soft(z):
    e = np.exp(z-z.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)


def analytic(p):
    return (p[:,:,None,None]*MASK).max(1).sum(2)


def update(p,r,crop,q,sigma=8):
    dist = ((crop[:,None]-r)**2).sum((2,3))/(2*sigma**2)
    return soft(np.log(p.clip(1e-30))+(-dist)[np.arange(len(q))[:,None],OWNER[:,q].T])


def design(p,r):
    mass = np.einsum('nh,hji->nji',p,MASK)
    best = (p[:,:,None,None]*MASK).max(1)
    D = ((r[:,None]-r[:,:,None])**2).sum((3,4))
    cols = [analytic(p),-(mass*np.log(mass.clip(1e-20))).sum(2)]
    for i,j in [(0,1),(1,2),(0,2)]:
        v = np.minimum(best[:,:,i],best[:,:,j])
        cols.extend([v]+[v*np.exp(-D[:,i,j,None]/s) for s in (128,512,2048)])
    z = np.stack(cols,2)
    return z-z.mean(1,keepdims=True)


def fit(p,r,o,y):
    # All three potential actions used only for offline training.
    gains = []
    for j in range(3):
        post = update(p,r,o[:,j],np.full(len(y),j))
        gains.append((post.argmax(1)==y).astype(float))
    z = design(p,r)
    a = z.reshape(-1,z.shape[-1])
    return np.linalg.solve(a.T@a+.1*np.eye(a.shape[1]),a.T@np.stack(gains,1).ravel())


def priors(x,cfg):
    with np.load('b06/loop3.npz') as f:
        p = cell.forward(list(f.values()),x[:,:,:6],3)[0].astype(float)
    return p,soft(robust(x,cfg[:4]).astype(float)*cfg[4])


def tune():
    x,r,o,y = data(20000)
    best = np.inf
    for w in [.125,.25,.5,1,2,4,8]:
        for u in [0,.1,.5,1]:
            for v in [0,.1,.5,1]:
                cost = robust(x,[1,w,u,v]).astype(float)
                for t in [.5,1,2,4,8,16]:
                    loss = -np.log(soft(cost*t)[np.arange(len(y)),y].clip(1e-30)).mean()
                    if loss<best:
                        best,cfg = loss,[1,w,u,v,t]
    return cfg


def run(start,extra=None,sigma=8):
    cfg = tune()
    x,r,o,y = data(10000)
    weights = fit(priors(x,cfg)[0],r,o,y)
    np.save(ROOT/'policy.npy',weights)
    x,r,o,y = data(start)
    p,b = priors(x,cfg)
    n = len(y)
    qa = analytic(b).argmax(1)
    qm = (design(p,r)@weights).argmax(1)
    actions = dict(rule=(b,qa),model=(p,qm),same_rule=(p,qa),same_model=(b,qm),
                   loop_analytic=(p,analytic(p).argmax(1)),fixed=(p,np.ones(n,int)))
    if extra:
        actions.update(extra(p,b,r))
    stats = dict(rule_config=cfg,action_disagreement=int((qa!=qm).sum()))
    records = {}
    tag = str(start) if sigma==8 else f"{start}_sigma{sigma}"
    with (ROOT/f'{tag}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','truth','method','query','prediction','confidence','release80'])
        for name,(prior,q) in actions.items():
            post = update(prior,r,o[np.arange(n),q],q,sigma)
            score = post.max(1)
            order = np.argsort(-score,kind='stable')
            fail = post.argmax(1)!=y
            records[name] = score,fail
            stats[name] = [int(fail[order[:k]].sum()) for k in (n//2,4*n//5,n)]
            writer.writerows(zip(np.arange(start,start+n),y,[name]*n,q,post.argmax(1),score,
                                 (order.argsort()<4*n//5).astype(int)))
    pairs = [('rule','model'),('loop_analytic','model'),('fixed','model'),('rule','same_rule')]
    if extra:
        pairs.extend([('bayes_rule','bayes_loop'),('loop_analytic','bayes_loop'),('rule','bayes_rule')])
    deltas = {a+'-'+b:[] for a,b in pairs}
    rng = np.random.default_rng(71)
    for _ in range(20):
        idx = np.sort(rng.integers(n,size=(100,n)),axis=1)
        errors = {}
        for name,(score,fail) in records.items():
            order = np.argsort(-score[idx],axis=1,kind='stable')[:,:4*n//5]
            errors[name] = fail[np.take_along_axis(idx,order,axis=1)].mean(1)
        for a,b in pairs:
            deltas[a+'-'+b].extend(errors[a]-errors[b])
    stats['CI'] = {k:np.percentile(v,[2.5,97.5]).round(5).tolist() for k,v in deltas.items()}
    (ROOT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    run(30000)
