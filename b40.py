"""Predict noise-conditional value of replacing tick 5 by tick 6, then abstain to 5."""
from b40_noise import ROOT,P,R,TRAIN,CAL,TEST,np,json,two,read,draws
from b39_train import Value,torch,F,features
from b392 import gain_models,conservative
from b39 import interval
import csv


def data(ids):
    parts = []
    for j in ids:
        with np.load(ROOT/f'noise{j}.npz') as a:
            f = a['features'].reshape(160*P,-1)
            err = (a['pred']!=a['truth'][:,None,None,None]).reshape(-1,R,2)
            parts.append((f,err,np.repeat(a['seed'],P)))
    return tuple(map(np.concatenate,zip(*parts)))


def labels(err):
    gain = err[:,:,0].astype(int)-err[:,:,1]
    halves = gain.reshape(len(err),2,R//2).sum(2)
    return np.column_stack([(gain==1).mean(1),(gain==-1).mean(1),(gain==0).mean(1),
                            (halves>0).mean(1)])


def fit(x,t,seed):
    torch.manual_seed(seed)
    model = Value(x.shape[1],4)
    x,t = torch.Tensor(x),torch.Tensor(t)
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.001))
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.03)
    for _ in range(22):
        for i in torch.randperm(len(x)).split(512):
            out = model(x[i])
            loss = F.cross_entropy(out[:,:3],t[i,:3])+.5*F.binary_cross_entropy_with_logits(out[:,3],t[i,3])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def probs(logits):
    return torch.cat([logits[...,:3].softmax(-1),logits[...,3:].sigmoid()],-1)


def rescale(p,ab):
    # Shared temperature for the categorical distribution, one slope for the binary head.
    x = torch.cat([p[:,:3].clamp_min(1e-8).log(),torch.logit(p[:,3:],eps=1e-6)],1)
    return probs(x*ab[[0,0,0,1]].exp()+ab[2:])


def calibrate(p,t):
    ab = torch.zeros(6,requires_grad=True)
    opt = torch.optim.LBFGS([ab],max_iter=80,line_search_fn='strong_wolfe')
    t = torch.Tensor(t)
    def closure():
        opt.zero_grad()
        q = rescale(p,ab)
        loss = -(t[:,:3]*q[:,:3].clamp_min(1e-8).log()).sum(1).mean()
        loss = loss+F.binary_cross_entropy(q[:,3],t[:,3])+.0001*ab.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return ab.detach()


def stump(f,err):
    candidates = []
    for col in range(37,f.shape[1]):
        for cut in np.quantile(f[:,col],np.arange(.1,1,.1)):
            left = f[:,col]<=cut
            a,b = [err[mask].sum((0,1)) for mask in (left,~left)]
            candidates.append((int(a.min()+b.min()),col,float(cut),int(a.argmin()),int(b.argmin())))
    return min(candidates)


def train():
    x,e,_ = data(TRAIN)
    t = labels(e)
    nets = [fit(x,t,s) for s in (40,41,42)]
    xf,ef,_ = data(CAL)
    with torch.no_grad():
        p = torch.stack([probs(m(torch.Tensor(xf))) for m in nets]).mean(0)
    ab = calibrate(p,labels(ef))
    rule = stump(xf,ef)
    torch.save([m.state_dict() for m in nets],ROOT/'models.pt')
    info = dict(adjustment=ab.tolist(),stump=rule,prior=t.mean(0).tolist())
    (ROOT/'calibration.json').write_text(json.dumps(info,indent=2)+'\n')
    return nets,info


@torch.no_grad()
def choose(nets,info,x):
    p = torch.stack([probs(m(torch.Tensor(x))) for m in nets])
    avg = p.mean(0)
    q = rescale(avg,torch.Tensor(info['adjustment']))
    spread = (p[:,:,0]-p[:,:,1]).std(0,unbiased=False).numpy()
    raw,cal = avg.numpy(),q.numpy()
    gain = cal[:,0]-cal[:,1]
    _,col,cut,a,b = info['stump']
    actions = dict(fixed=np.zeros(len(x),int),late=np.ones(len(x),int),
                   geometry=np.where(x[:,col]<=cut,a,b),raw=(raw[:,0]>raw[:,1]).astype(int),
                   calibrated=(gain>0).astype(int),
                   selective=((gain>spread)&(cal[:,3]>=.5)).astype(int))
    return actions,raw,cal,spread


def prior_model(ids,x):
    # Original B39.2 may also request 4,7,8; regenerate those outcomes only when chosen.
    ticks = conservative(gain_models(),x,1)[0]+4
    preds = np.zeros((len(x),R),int)
    for b,j in enumerate(ids):
        z,c,y,_ = read(j)
        grid,_,sigma,drift = draws(j,c)
        for k in (4,7,8):
            local = np.where(ticks[b*160*P:(b+1)*160*P]==k)[0]
            if not len(local):
                continue
            i,m = local//P,local%P
            rng = np.random.default_rng(j+50000000+k*1000)
            extra = c[:,None,None,k]+rng.normal(size=(len(c),P,R,3,2))*sigma+drift*k/8
            extra[:,:,0] = grid[:,:,k]
            a = np.repeat(grid[i,m,3],R,0)
            scores = two(np.repeat(z[i],R,0),a,extra[i,m].reshape(-1,3,2),3,k)
            preds[b*160*P+local] = (scores.argmin(1).reshape(-1,R)!=y[i,None])
    return ticks,preds


def evaluate(nets,info):
    report = {}
    with (ROOT/'jobs.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('bank run seed pilot common method tick errors rescued harmed forecast_net'.split())
        for name,ids in [('A',[j for j in TEST if (j//2)%2==0]),('B',[j for j in TEST if (j//2)%2])]:
            x,e,seeds = data(ids)
            with np.load(ROOT/'release.npz') as masks:
                keep = np.repeat(np.concatenate([masks[str(j)] for j in ids]),P)
            actions,raw,q,spread = choose(nets,info,x)
            ticks,other = prior_model(ids,x)
            actions['b392'] = ticks-5
            losses,stats = {},{}
            for method,idx in actions.items():
                err = np.where(idx[:,None]==0,e[:,:,0],np.where(idx[:,None]==1,e[:,:,1],other))
                new = (e[:,:,0]&~err).sum(1)
                harm = (~e[:,:,0]&err).sum(1)
                losses[method] = (keep*err.sum(1)).reshape(len(ids),-1).sum(1)
                prediction = raw if method=='raw' else q
                value = (prediction[:,0]-prediction[:,1])*R*(idx==1)
                valid = method not in ('b392','geometry','fixed')
                stats[method] = dict(errors=int(losses[method].sum()),all_errors=int(err.sum()),
                                     switched=int((idx[keep]!=0).sum()),help=int(new[keep].sum()),
                                     harm=int(harm[keep].sum()),estimated=float(value[keep].sum()) if valid else None)
                out.writerows(zip([name]*len(x),np.repeat(ids,160*P),seeds,np.tile(np.arange(P),len(x)//P),
                                  keep.astype(int),[method]*len(x),idx+5,err.sum(1),new,harm,
                                  value if valid else ['']*len(x)))
            stats['saved'] = {k:interval(v-losses['selective']) for k,v in losses.items() if k!='selective'}
            stats['passed'] = all(stats['saved'][k][1]>0 for k in ('fixed','geometry'))
            stats['released_jobs'] = int(keep.sum()//P)
            stats['released_trials'] = int(keep.sum()*R)
            g = e[keep,:,0].astype(int)-e[keep,:,1]
            halves = g.reshape(len(g),2,-1).sum(2)
            pilot = halves[:,0]>0
            stats['repeat'] = dict(half_correlation=float(np.corrcoef(halves.T)[0,1]),
                positive_first=int(pilot.sum()),positive_again=int((halves[pilot,1]>0).sum()),
                single_again=float((g[g[:,0]>0,1]>0).mean()),
                cross_half_net=int(halves[pilot,1].sum()),
                first_draw_net_on_rest=int(g[g[:,0]>0,1:].sum()),
                opposite=int(((halves[:,0]*halves[:,1])<0).sum()))
            t = labels(e[keep])
            stats['scores'] = {}
            for key,pred in [('prior',np.broadcast_to(info['prior'],t.shape)),('raw',raw[keep]),('calibrated',q[keep])]:
                cat = (pred[:,:3]**2-2*pred[:,:3]*t[:,:3]).sum(1)+1
                binary = pred[:,3]**2-2*pred[:,3]*t[:,3]+t[:,3]
                stats['scores'][key] = [float(cat.mean()),float(binary.mean())]
            report[name] = stats
            np.savez_compressed(ROOT/f'policy{name}.npz',seed=seeds,common=keep,raw_probs=raw,cal_probs=q,
                                spread=spread,other_errors=other,**actions)
            print(name,stats,flush=True)
    (ROOT/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    evaluate(*train())
