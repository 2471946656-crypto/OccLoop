"""Policy-relative value regression. Only prefix observations enter the selectors."""
import json
from b42_bank import ROOT,TRAIN,CAL,COUNT,np,sequence
from b41 import decide,features,outcomes,torch
from b412 import monitor,thresholds
from b402_fit import tree,classify

MODELS = ('risk','instant','direct','geometric','blind_gate')


def observe(entry,pilot):
    with np.load('b41/reference.npz') as f:
        ref = f['mu'],f['scale'],f['precision']
        bounds = thresholds(f['calibration'])
        cut = f['cutoff']
    acts,ok,d,q = decide(entry,pilot,ref,cut)
    a = np.nan_to_num(entry)
    b = np.nan_to_num(pilot)
    x = features(a,b,3)[1]
    # Symmetric motion statistics. All centers in observed x order, no identities.
    v = (a[:,-1,:,0]-a[:,0,:,0])/.4
    delta = b[:,:,0]-a[:,-1,:,0]
    residual = delta-.575*v
    dx = np.diff(b[:,:,0],axis=1)
    dv = np.diff(v,axis=1)
    separation = np.linalg.norm(b-np.roll(b,1,axis=1),axis=2)
    summary = np.column_stack([dx.min(1),dx.sum(1),separation.min(1),
                               abs(delta).mean(1),abs(residual).mean(1),abs(v).mean(1),
                               (delta*v).sum(1),x[:,46],x[:,47]-x[:,46]])
    summary[~ok] = 0
    # Mean of current and at most three preceding positions, excluding missing frames.
    count = np.cumsum(np.r_[0,ok])
    sums = np.vstack([np.zeros(summary.shape[1]),summary.cumsum(0)])
    end = np.arange(1,len(ok)+1)
    start = np.maximum(0,end-4)
    context = (sums[end]-sums[start])/(count[end]-count[start]).clip(min=1)[:,None]
    current = np.column_stack([summary,dx,dv,abs(residual),np.sort(separation),
                               np.sort(abs(delta)),np.sort(abs(v)),x[:,-5:]])
    interaction = np.column_stack([context,summary-context,summary*context])
    geom = np.column_stack([current,interaction])
    score = np.nan_to_num(q)
    network = np.column_stack([score,score**2,score[:,None]*summary])
    full = np.column_stack([geom,network])
    designs = dict(risk=full,instant=np.column_stack([current,network]),direct=full,
                   geometric=geom,blind_gate=geom)
    _,veto = monitor(d,*bounds)
    acts['rolling'] = acts['b402']*(~veto)
    return acts,ok,designs,np.column_stack([x,geom]),q,d


def dataset(j):
    with np.load(ROOT/f'run{j:02d}.npz') as f:
        c,y = f['centers'],f['truth']
    pred = outcomes(c.reshape(-1,19,3,2)).reshape(COUNT,2,4,2)
    err = pred!=y[:,None,None,None]
    gain = (err[:,:,:,0].astype(int)-err[:,:,:,1]).mean(2)
    return c,pred,gain


def training_rows(ids):
    rows = []
    for j in ids:
        c,_,g = dataset(j)
        for flip in (False,True):
            index = np.arange(COUNT),sequence(j,4,flip)
            z = c[index]
            acts,ok,designs,x,*_ = observe(z[:,:5],z[:,10])
            rows.append(dict(**designs,proposal=acts['b402'],valid=ok,x=x,gain=g[index]))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def eligible(model,valid,proposal):
    return valid if model in ('direct','geometric') else valid&(proposal==1)


def predict(x,model):
    return (x-np.array(model['mean']))/np.array(model['scale'])@model['weights']+model['intercept']


def fit(name,t,v):
    train = eligible(name,t['valid'],t['proposal'])
    val = eligible(name,v['valid'],v['proposal'])
    x,y = t[name][train],t['gain'][train]
    mu,sd = x.mean(0),x.std(0).clip(min=1e-6)
    z = (x-mu)/sd
    candidates = []
    for reg in (1.,10.,100.,1000.):
        w = np.linalg.solve(z.T@z+reg*np.eye(z.shape[1]),z.T@(y-y.mean()))
        model = dict(mean=mu.tolist(),scale=sd.tolist(),weights=w.tolist(),intercept=float(y.mean()),
                     reg=reg,n=int(train.sum()))
        q = predict(v[name][val],model)
        for threshold in (0.,.01,.025,.05,.1):
            sel = q>threshold
            net = int(round(4*v['gain'][val][sel].sum()))
            candidates.append((net,-int(sel.sum()),reg,threshold,model))
    net,minus_count,_,threshold,model = max(candidates,key=lambda r:r[:4])
    return dict(**model,threshold=threshold,cal_net=net,cal_switches=-minus_count)


def select(entry,pilot,models):
    acts,ok,designs,x,q,d = observe(entry,pilot)
    acts['refit'] = classify(x,models['refit'])*ok
    values = {}
    for name in MODELS:
        valid = eligible(name,ok,acts['b402'])
        pred = predict(designs[name],models[name])
        acts[name] = (valid&(pred>models[name]['threshold'])).astype(int)
        values[name] = np.where(valid,pred,np.nan)
    return acts,dict(eligible=ok,distance=d,forecast=q,**{'value_'+k:v for k,v in values.items()})


if __name__=='__main__':
    torch.set_num_threads(2)
    t,v = training_rows(TRAIN),training_rows(CAL)
    models = {name:fit(name,t,v) for name in MODELS}
    for k,m in models.items():
        print(k,m['n'],m['reg'],m['threshold'],m['cal_net'],m['cal_switches'])
    models['refit'] = tree(t['x'][t['valid']],t['gain'][t['valid']],3)
    (ROOT/'models.json').write_text(json.dumps(models,indent=2)+'\n')
