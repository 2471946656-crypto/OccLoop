"""Learn when to trust the motion-sensitive B34 expert over residual B35."""
from b36_bank import ROOT, BANKS, MODES, np, PERM
from b35 import torch, nn, F, json, csv, ends, INV, residual, previous, release, margin, ci
from b35_audit import models
from b34 import sensor, evidence, standard

SEEDS = (36,37,38)
NAMES = ('dp','cubic','ridge','blend','b34','b35','equal','plain','trust','trust37','trust38')


def load(base):
    n,kind = BANKS[base]
    parts = []
    for j in range(n//60):
        with np.load(ROOT/f'{base}_{j}.npz') as f:
            parts.append([f[k] for k in ('seed','observed','centers','label')])
    ids,z,x,y = map(np.concatenate,zip(*parts))
    np.testing.assert_array_equal(ids,np.arange(base,base+n))
    return z[...,:2].mean(3).astype(float),x,np.repeat(y,x.shape[1])


def observe(data,seed):
    z,x,_ = data
    frames = [sensor(x[:,j],2,seed,x.shape[1]>1) for j in range(x.shape[1])]
    t,p = [np.stack(a,axis=1).reshape(-1,*a[0].shape[1:]) for a in zip(*frames)]
    return z.reshape(-1,10,3,2),t,p


@torch.no_grad()
def signals(obs,experts):
    z,t,p = obs
    net,gate,scorer = experts
    f,a,b,d,_ = evidence(net,z,t,p)
    left = gate(f,a,b)[0].softmax(1).numpy()
    r,c,h = residual(z,t,p)
    right = scorer(r).softmax(1).numpy()
    start,u,end,v = ends(z)
    disp = end[:,PERM[INV]]-start[:,None]
    # Likelihood proxy for observed endpoint velocities under coherent motion.
    err = ((u[:,None]-.25*disp)**2+(v[:,PERM[INV]]-.46*disp)**2).sum(2)
    motion = -err
    i = np.arange(len(z))
    l,j = left.argmax(1),right.argmax(1)
    features = [left.max(1),right.max(1),left[i,j],right[i,l],l==j,
                np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1),
                np.log1p(30*err.min(1)),np.log1p(30*margin(motion)),
                np.log1p(-100*c.max(1)),np.log1p(-200*h.max(1)),
                np.log1p(-d.max(1)),np.log1p(margin(d)),
                (t==4).any(1),(t==2).any(1),(t==6).any(1)]
    for s in (motion,d,c,h):
        q = standard(s)
        features.extend([q[i,l],q[i,j],margin(q)])
    return np.column_stack(features),left,right,d,c,h,motion


class Trust(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(28,32),nn.Tanh(),nn.Linear(32,12),nn.Tanh(),nn.Linear(12,1))

    def forward(self,x):
        return self.body(x).flatten().sigmoid()


def fit(train,seed,aux):
    x,a,b,y = train
    torch.manual_seed(seed)
    model = Trust()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004)
    win = a.argmax(1)==y
    valid = win^(b.argmax(1)==y)
    for _ in range(45):
        for ix in torch.randperm(len(y)).split(256):
            w = model(x[ix])
            prob = w*a[ix,y[ix]]+(1-w)*b[ix,y[ix]]
            loss = -prob.clamp_min(1e-12).log().mean()
            mask = valid[ix]
            if aux and mask.any():
                loss = loss+.5*F.binary_cross_entropy(w[mask],win[ix][mask].float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def training(experts):
    inputs = []
    for base in (1200000,1300000):
        data = load(base)
        for j in range(4):
            obs = observe(data,base+3000000+j)
            inputs.append((*signals(obs,experts)[:3],data[2]))
    train = [torch.from_numpy(np.concatenate(a)) for a in zip(*inputs)]
    train[0] = train[0].float()
    train[-1] = train[-1].long()
    nets = [fit(train,36,False)]+[fit(train,s,True) for s in SEEDS]
    torch.save([model.state_dict() for model in nets],ROOT/'trust.pt')
    return nets


def blend(raw,coeff):
    _,_,_,d,c,_,motion = raw
    return sum(w*standard(s) for w,s in zip(coeff,(d,c,motion)))


def tune(raw,y):
    def key(w):
        q = blend(raw,w)
        err = q.argmax(1)!=y
        return (err[release(margin(q))].sum(),err.sum())
    return min([(i/10,j/10,(10-i-j)/10) for i in range(11) for j in range(11-i)],key=key)


@torch.no_grad()
def decide(raw,nets,coeff):
    f,l,r,d,c,h,_ = raw
    rule = blend(raw,coeff)
    weights = np.stack([m(torch.Tensor(f)).numpy() for m in nets],1)
    scores = [d,c,h,rule,l,r,(l+r)/2]
    scores += [w[:,None]*l+(1-w[:,None])*r for w in weights.T]
    pred = np.column_stack([s.argmax(1) for s in scores])
    conf = np.column_stack([margin(s) if i<4 else s.max(1) for i,s in enumerate(scores)])
    return pred,conf,weights


def reliability(pred,w,y):
    a,b = pred[:,4]==y,pred[:,5]==y
    mask = a^b
    pos,neg = w[a&~b],w[b&~a]
    diff = pos[:,None]-neg[None]
    return dict(n=int(mask.sum()),left_wins=len(pos),right_wins=len(neg),mean=float(w.mean()),
                auc=float(((diff>0)+.5*(diff==0)).mean()) if diff.size else None,
                brier=float(((w[mask]-a[mask])**2).mean()) if mask.any() else None,
                hits=int(((w[mask]>=.5)==a[mask]).sum()),
                fused_hits=int((pred[mask,8]==y[mask]).sum()))


def evaluate(base,experts,nets,coeff,cuts):
    data = load(base)
    obs = observe(data,base)
    raw = signals(obs,experts)
    pred,conf,w = decide(raw,nets,coeff)
    labels = data[-1]
    modes = MODES if BANKS[base][1] else ('ordinary',)
    np.savez_compressed(ROOT/f'sensor{base}.npz',ticks=obs[1],points=obs[2],features=raw[0],
                        left=raw[1],right=raw[2],weights=w)
    report = {}
    with (ROOT/f'{base}.csv').open('w',newline='') as stream:
        out = csv.writer(stream)
        out.writerow('seed mode truth ticks trust method pred confidence online matched'.split())
        for m,mode in enumerate(modes):
            ix = np.arange(m,len(labels),len(modes))
            y = labels[ix]
            online = conf[ix]>=cuts
            kept = np.apply_along_axis(release,0,conf[ix])
            err = pred[ix]!=y[:,None]
            wrong = (err&kept).astype(int)
            result = {}
            for j,name in enumerate(NAMES):
                result[name] = dict(matched=int(wrong[:,j].sum()),forced=int(err[:,j].sum()),
                                    released=int(online[:,j].sum()),wrong=int((online[:,j]&err[:,j]).sum()))
                out.writerows(zip(base+np.arange(len(ix)),[mode]*len(ix),y,(2**obs[1][ix]).sum(1),
                                  w[ix,1],[name]*len(ix),pred[ix,j],conf[ix,j],
                                  online[:,j].astype(int),kept[:,j].astype(int)))
            result['saved'] = {name:ci(wrong[:,j]-wrong[:,8]) for j,name in enumerate(NAMES[:8])}
            result['reliability'] = reliability(pred[ix],w[ix,1],y)
            result['pass'] = None
            if mode in ('aligned','decoy'):
                keys = [*NAMES[:4],'b35' if mode=='aligned' else 'b34']
                result['pass'] = all(result['saved'][name][1]>0 for name in keys)
            if mode=='ordinary':
                result['pass'] = result['trust']['matched']<=result['b34']['matched']+6
            print(base,mode,[result[n]['matched'] for n in NAMES],result['reliability'],flush=True)
            report[mode] = result
    if len(modes)==3:
        delta = w[1::3,1]-w[2::3,1]
        report['aligned_minus_decoy_weight'] = [float(delta.mean()),float((delta>0).mean())]
    (ROOT/f'{base}.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    experts = (*previous(),models()[1])
    nets = training(experts)
    cal = [load(b) for b in (1400000,1500000)]
    raw = tuple(map(np.concatenate,zip(*[signals(observe(data,b),experts)
                                         for data,b in zip(cal,(1400000,1500000))])))
    coeff = tune(raw,np.concatenate([a[-1] for a in cal]))
    cuts = np.sort(decide(raw,nets,coeff)[1],axis=0)[59:61].mean(0)
    (ROOT/'calibration.json').write_text(json.dumps(dict(coeff=coeff,cuts=dict(zip(NAMES,cuts))),indent=2)+'\n')
    for b in (1600000,1700000,1800000):
        evaluate(b,experts,nets,coeff,cuts)
