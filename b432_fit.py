"""Single-draw loss and recurrence prediction for frozen competing identity hypotheses."""
from b43_fit import ROOT,torch,F,np,json,observations,scores,veto,probabilities,dp,smooth,geometry
import torch.nn as nn

TRAIN = [*range(28,40),*range(44,56),*range(76,85)]
CAL = [*range(40,44),*range(56,60),*range(85,88)]
EXPERTS = ['b42','base','phase','linear','cubic','smooth','tuned','bounded']
GEO = EXPERTS[2:]
M = json.loads((ROOT/'model.json').read_text())


def observe(c,rule=None):
    x,ok = observations(c)
    s = scores(x,M)
    a = {k:v.argmin(1) for k,v in s.items()}
    prob = probabilities(s,M)
    a['b43'] = np.where(veto(prob,M['threshold']),a['tuned'],a['base'])
    a['dp'] = dp(c)
    a['fitted'] = dp(smooth(c))
    a['votes'] = np.eye(6)[np.stack([a[k] for k in GEO],1)].sum(1).argmax(1)
    choices = np.stack([a[k] for k in EXPERTS],1)
    fields = []
    for k in EXPERTS:
        val = s[k]
        l,r,t = np.sort(val,1)[:,:3].T
        scale = 1 if k in ('b42','base') else 100
        fields += [np.arcsinh(l*scale),np.log1p((r-l)*scale),np.log1p((t-l)*scale),
                   (r-l)/(abs(l)+r-l+1e-5)]
    i,j = np.triu_indices(len(EXPERTS),1)
    fields.extend((choices[:,i]==choices[:,j]).T)
    if rule is not None:
        a['refit'] = geometry(x,*rule).argmin(1)
    return np.column_stack(fields),choices,a,ok,x


def dev(ids,grid=False):
    parts = []
    candidates = {(a,b):0 for a in (0,.25,.5,.75,.9,1.) for b in (.1,.3,1.,3.,10.)}
    for j in ids:
        with np.load(ROOT/f'run{j:02d}.npz') as f:
            y = np.repeat(f['truth'],4)
            obs,p,_,ok,x = observe(f['restored'])
        if grid:
            for key in candidates:
                candidates[key] += int(((geometry(x,*key).argmin(1)!=y)&ok).sum())
        e = (p!=y[:,None])
        repeat = e.reshape(-1,4,len(EXPERTS))
        target = ((repeat.sum(1,keepdims=True)-repeat)==3).reshape(e.shape)
        parts.append((obs,p,e,target,ok))
    return (*map(np.concatenate,zip(*parts)),sorted((v,*k) for k,v in candidates.items()))


def network(n):
    return nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2*len(EXPERTS)))


def run(net,x,mu,sd):
    with torch.no_grad():
        z = torch.Tensor((x-mu)/sd).clamp(-6,6)
        p = net(z).sigmoid().numpy()
    return np.split(p,2,axis=1)


def fit():
    torch.set_num_threads(2)
    torch.manual_seed(432)
    x,p,e,t,ok,rules = dev(TRAIN,True)
    u,q,f,g,valid,_ = dev(CAL)
    mu,sd = x[ok].mean(0),x[ok].std(0).clip(min=.05)
    z = torch.Tensor((x[ok]-mu)/sd).clamp(-6,6)
    labels = torch.Tensor(np.column_stack([e,t])[ok])
    net = network(z.shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    candidates = []
    for epoch in range(45):
        for idx in torch.randperm(len(z)).split(128):
            loss = F.binary_cross_entropy_with_logits(net(z[idx]),labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch+1)%5:
            continue
        now,later = run(net,u,mu,sd)
        for weight in (0,.25,.5,1.,2.):
            select = (now+weight*later).argmin(1)
            mistakes = f[np.arange(len(f)),select]|~valid
            cnt = int(mistakes.sum())
            recurrent = int(mistakes.reshape(-1,4).all(1).sum())
            obj = cnt+2*recurrent
            brier = float(((now-f)**2+(later-g)**2).mean())
            candidates.append([obj,cnt,recurrent,brier,weight,epoch+1])
            if len(candidates)==1 or candidates[-1]<best:
                best = candidates[-1]
                weights = {k:v.detach().clone() for k,v in net.state_dict().items()}
                prior = float(mistakes.reshape(-1,4)[:,1:].all(1).mean())
    torch.save(weights,ROOT/'router.pt')
    info = dict(experts=EXPERTS,mu=mu.tolist(),sd=sd.tolist(),grid=rules,weight=best[4],
                selected=best,calibration=sorted(candidates),prior=prior)
    print(best,prior,rules[:2])
    (ROOT/'router.json').write_text(json.dumps(info,indent=2)+'\n')


def restore():
    m = json.loads((ROOT/'router.json').read_text())
    net = network(len(m['mu']))
    net.load_state_dict(torch.load(ROOT/'router.pt',weights_only=True))
    return net.eval(),m


def infer(c,net,m):
    x,p,a,ok,_ = observe(c,m['grid'][0][1:])
    now,later = run(net,x,m['mu'],m['sd'])
    idx = np.arange(len(x))
    pick = (now+m['weight']*later).argmin(1)
    a['instant'] = p[idx,now.argmin(1)]
    a['forced'] = p[idx,(now+later).argmin(1)]
    a['router'] = p[idx,pick]
    disagree = (p!=a['router'][:,None]).mean(1)
    aux = dict(pick=pick,disagree=disagree,now=now[idx,pick],future=later[idx,pick])
    return ({k:np.where(ok,v,-1).reshape(-1,4) for k,v in a.items()},
            {k:v.reshape(-1,4) for k,v in aux.items()})


if __name__=='__main__':
    fit()
