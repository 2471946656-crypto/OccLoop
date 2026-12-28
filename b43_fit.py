"""Anonymous path ranking, motion-offset control and single-draw conditional risk."""
import json
import torch
import torch.nn.functional as F
from b43_bank import ROOT,TRAIN,CAL,np
from b422_fit import bank,flatten,EXIT,FIRST,SECOND,NAMES,logits
from b422 import dp
from b423_audit import smooth

BASE = range(14)
RISK = range(14,20)
RULES = ('cubic','smooth','linear','phase','bounded')
OLD = json.loads((ROOT.parent/'b42/weights.json').read_text())


def extra(z,a,b):
    # Estimate boundary points using common five-frame tracks. A transient excursion
    # is modeled as a shared horizontal residual within a path, independent across parts.
    slopes = np.arange(-2,3)[None,:,None]
    s = z[:,:5,: ,0]
    t = z[:,5:,:,0]
    v = (s*slopes).sum(1)[:,None]
    w = (t*slopes).sum(1)[:,EXIT]
    x = s.mean(1)[:,None]+.4*v
    y = t.mean(1)[:,EXIT]-.4*w
    def residual(obs,r):
        return obs-x-(y-x)*r*r*(3-2*r)-r*(1-r)*((1-r)*v-r*w)
    l = residual(a[:,FIRST,0],.375)
    r = residual(b[:,SECOND,0],.625)
    bias = (l+r)/2
    diff = r-l
    clipped = bias.clip(-.10,.10)
    features = [(diff**2).sum(2),((l-clipped)**2+(r-clipped)**2).sum(2),
                np.abs(diff).sum(2),np.abs(bias).max(2),
                ((np.abs(bias)-.14).clip(min=0)**2).sum(2)]
    return np.stack(features,-1).reshape(len(z),6,36,-1).astype('f')


def observations(c):
    x,ok = bank(c)
    z,a,b,_ = flatten(c)
    u = np.concatenate([extra(z[i:i+128],a[i:i+128],b[i:i+128]) for i in range(0,len(z),128)])
    return np.concatenate([x,u],axis=-1),ok


def load(ids):
    chunks = []
    for j in ids:
        with np.load(ROOT/f'run{j:02d}.npz') as f:
            x,ok = observations(f['restored'])
            chunks.append((x,ok,np.repeat(f['truth'],4)))
    return tuple(map(np.concatenate,zip(*chunks)))


def train(x,ok,y):
    torch.manual_seed(43)
    a = torch.from_numpy(x[ok])
    labels = torch.LongTensor(y[ok])
    scale = a.mean((0,1,2)).clamp_min(1e-6)
    a /= scale
    theta = torch.zeros(a.shape[-1],requires_grad=True)
    opt = torch.optim.Adam([theta],lr=.055)
    for epoch in range(22):
        for idx in torch.randperm(len(a)).split(256):
            loss = F.cross_entropy(logits(a[idx],theta.exp()),labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(scale=scale.tolist(),weights=theta.detach().exp().tolist(),
                fields=NAMES+['differential','bounded_bias','absolute_diff','max_bias','excess'])


def geometry(x,alpha,beta):
    return (alpha*x[:,:,:,12]+(1-alpha)*x[:,:,:,4]+beta*x[:,:,:,5]).min(2)


def grid(x,ok,y):
    candidates = []
    for alpha in (0,.25,.5,.75,.9,1.):
        for beta in (.1,.3,1.,3.,10.):
            pred = geometry(x,alpha,beta).argmin(1)
            candidates.append((int((pred[ok]!=y[ok]).sum()),alpha,beta))
    return sorted(candidates)


def scores(x,model):
    data = torch.from_numpy(x)/torch.Tensor(model['scale'])
    old = torch.from_numpy(x[:,:,:,:11])/torch.Tensor(OLD['scale'])
    ll = logits(data,torch.Tensor(model['weights'])).numpy()
    oldll = logits(old,torch.Tensor(OLD['selected']['w'])).numpy()
    scores = dict(base=-ll,b42=-oldll,tuned=geometry(x,*model['grid'][0][1:]))
    for k,columns in zip(RULES,([3,5],[4,5],[2,5],[5,8,10],[12,5])):
        scores[k] = x[:,:,:,columns].sum(3).min(2)
    ablated = torch.Tensor(OLD['selected']['w'])
    ablated[8] = 0
    scores['no_phase'] = -logits(old,ablated).numpy()
    return scores


def evidence(s):
    # Only current-sample alternative costs. No run identifier or repeated measurement.
    p,q = s['base'].argmin(1),s['tuned'].argmin(1)
    i = np.arange(len(p))
    features = []
    for k,val in s.items():
        if k=='no_phase':
            continue
        first,second = np.sort(val,axis=1)[:,:2].T
        gap = second-first
        best = val.argmin(1)
        features += [np.log1p(gap*(1 if k in ('b42','base') else 100)),
                     gap/(abs(first)+gap+1e-5),best!=p,best!=q]
    return np.column_stack(features)


def fit_risk(s,ok,y):
    x = evidence(s)
    p = s['base'].argmin(1)
    q = s['tuned'].argmin(1)
    e = (p!=y).reshape(-1,4)
    other_wrong = e.sum(1,keepdims=True)-e
    target = np.column_stack([p!=y,q!=y,other_wrong.ravel()==3])
    mu,sd = x[ok].mean(0),x[ok].std(0).clip(min=.1)
    z = torch.Tensor((x[ok]-mu)/sd)
    t = torch.Tensor(target[ok])
    w = torch.zeros(z.shape[1],3,requires_grad=True)
    b = torch.zeros(3,requires_grad=True)
    opt = torch.optim.LBFGS([w,b],max_iter=90,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z@w+b,t,reduction='sum')+3*w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return dict(mu=mu.tolist(),scale=sd.tolist(),weights=w.detach().tolist(),bias=b.detach().tolist())


def probabilities(s,model):
    m = model['risk']
    val = ((evidence(s)-m['mu'])/m['scale'])@m['weights']+m['bias']
    return 1/(1+np.exp(-val.clip(-40,40)))


def veto(prob,threshold):
    return (prob[:,0]-prob[:,1]>threshold)&(prob[:,0]>.25)


def calibrate(s,ok,y,model):
    prob = probabilities(s,model)
    p,q = s['base'].argmin(1),s['tuned'].argmin(1)
    trials = []
    for threshold in (0,.025,.05,.10,.20,.35,.5,1.):
        route = veto(prob,threshold)&ok&(p!=q)
        errors = int(((np.where(route,q,p)!=y)&ok).sum())
        trials.append([errors,int(route.sum()),threshold])
    model['calibration'] = sorted(trials)
    model['threshold'] = model['calibration'][0][2]
    model['rate'] = float(((p!=y).reshape(-1,4)[:,1:].all(1)).mean())
    current = p!=y
    print('cal',model['calibration'],int(current[ok].sum()),model['rate'])


def infer(c,m):
    x,ok = observations(c)
    s = scores(x,m)
    prob = probabilities(s,m)
    pred = {k:v.argmin(1) for k,v in s.items()}
    pred['dp'] = dp(c)
    pred['fitted'] = dp(smooth(c))
    pred['b43'] = np.where(veto(prob,m['threshold']),pred['tuned'],pred['base'])
    return {k:np.where(ok,p,-1).reshape(-1,4) for k,p in pred.items()},prob.reshape(-1,4,3)


if __name__=='__main__':
    torch.set_num_threads(2)
    x,ok,y = load(BASE)
    m = train(x,ok,y)
    m['grid'] = grid(x,ok,y)
    print('trained',m['grid'][:2],flush=True)
    del x
    x,ok,y = load([*RISK,*range(60,68)])
    m['risk'] = fit_risk(scores(x,m),ok,y)
    x,ok,y = load([*CAL,*range(68,76)])
    calibrate(scores(x,m),ok,y,m)
    (ROOT/'model.json').write_text(json.dumps(m,indent=2)+'\n')
