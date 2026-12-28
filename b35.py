"""Six endpoint hypotheses. Only deviations from the predicted paths reach the GRU."""
from b35_bank import np, ROOT, SIZES, MODES, PERM
from b34 import torch, nn, F, json, csv, sensor, memory, Gate, predict, margin
from b33 import ends, INV, release
from b33_dp import smooth

NAMES = ('dp','cubic','ridge','b34','mixed','paired')


def load(base):
    rows = []
    for j in range(SIZES[base]//60):
        with np.load(ROOT/f'{base}_{j}.npz') as f:
            rows.append([f[k] for k in ('seed','label','decoy','observed','centers')])
    seeds,y,k,z,x = map(np.concatenate,zip(*rows))
    np.testing.assert_array_equal(seeds,np.arange(base,base+SIZES[base]))
    return z[...,:2].mean(3).astype(float),x,y,k


def observe(data,seed):
    z,x,y,k = data
    frames = [sensor(x[:,m],2,seed,True) for m in range(3)]
    ticks,p = [np.stack(a,axis=1).reshape(-1,*a[0].shape[1:]) for a in zip(*frames)]
    return z.reshape(-1,10,3,2),ticks,p


def residual(z,ticks,p):
    # Remove the common horizontal sensor translation. The mean predicted
    # trajectory is permutation invariant. Use the same correction for rules.
    a,u,b,v = ends(z)
    a,u = a[:,None,None],u[:,None,None]
    b,v = b[:,PERM[INV]][:,:,None],v[:,PERM[INV]][:,:,None]
    t = ticks[:,None,:,None]/8
    pred = a+(b-a)*t*t*(3-2*t)+t*(1-t)*((1-t)*u-t*v)
    order = pred.argsort(-1).argsort(-1)
    xy = np.take_along_axis(p,p[...,0].argsort(-1)[...,None],axis=2)
    aligned = np.take_along_axis(xy[:,None],order[...,None],axis=3)
    r = aligned[...,0]-pred
    r -= r.mean(-1,keepdims=True)
    lateral = aligned[...,1]-aligned[...,1].mean(-1,keepdims=True)
    g = 16*(t*(1-t))**2
    # Ridge-integrated cost under a single smooth hidden displacement per disk.
    raw = (r*r).sum((2,3))
    gain = ((g*r).sum(2)**2).sum(2)/((g*g).sum(2)[:,:,0]+.20)
    feats = np.stack(np.broadcast_arrays(15*r,150*r*r,6*lateral,t,g),-1)
    return torch.Tensor(feats),-raw,gain-raw


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(5,16,batch_first=True)
        self.read = nn.Sequential(nn.Linear(16,12),nn.Tanh(),nn.Linear(12,1))

    def forward(self,x):
        # Pool the same recurrent scorer over anonymous objects.
        n,h,t,o,f = x.shape
        _,last = self.cell(x.transpose(2,3).reshape(n*h*o,t,f))
        return self.read(last[0]).reshape(n,h,o).sum(2)


def train():
    data = load(700000)
    cases = [residual(*observe(data,3500000+i))[0].reshape(480,3,6,3,3,5) for i in range(8)]
    y = torch.tensor(data[2],dtype=torch.long)
    models = []
    for paired in (False,True):
        torch.manual_seed(35)
        model = Scorer()
        opt = torch.optim.AdamW(model.parameters(),lr=.005)
        for epoch in range(96):
            for j in torch.randperm(len(y)).reshape(-1,48):
                score = model(cases[epoch%8][j].flatten(0,1))
                ce = F.cross_entropy(score,y[j].repeat_interleave(3),reduction='none').reshape(-1,3)
                loss = ce.mean()
                if paired:
                    q = score.softmax(1).reshape(-1,3,6)
                    consistency = (q-q.mean(1,keepdim=True)).square().sum(2).mean()
                    loss = .7*loss+.3*ce.amax(1).mean()+.5*consistency
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
        models.append(model.eval())
    torch.save([m.state_dict() for m in models],ROOT/'models.pt')
    return models


def previous():
    gate = Gate()
    gate.load_state_dict(torch.load('b34/gate.pt',weights_only=True))
    return memory(),gate.eval()


@torch.no_grad()
def single_batch(obs,models,old):
    z,t,p = obs
    inp,cubic,ridge = residual(z,t,p)
    score = [-smooth(z,t,p),cubic,ridge]
    pred = [s.argmax(1) for s in score]
    conf = [margin(s) for s in score]
    out,c,_ = predict(*old,z,t,p)
    pred.append(out[:,3])
    conf.append(c[:,3])
    for net in models:
        s = net(inp)
        pred.append(s.argmax(1).numpy())
        conf.append(s.softmax(1).amax(1).numpy())
    return [np.stack(a,1) for a in (pred,conf)]


def infer(obs,models,old):
    return [a.reshape(-1,3,len(NAMES)) for a in single_batch(obs,models,old)]


def ci(d):
    sample = np.random.default_rng(35).choice(d,(10000,len(d))).sum(1)
    return [int(d.sum()),*np.percentile(sample,[1.25,98.75]).tolist()]


def evaluate(base,models,old,cuts):
    data = load(base)
    y,k = data[2:]
    obs = observe(data,base)
    pred,c = infer(obs,models,old)
    online = c>=cuts
    kept = np.apply_along_axis(release,0,c)
    err = (pred!=y[:,None,None]).astype(int)
    wrong = err*kept
    stats = {}
    with (ROOT/f'{base}.csv').open('w',newline='') as stream:
        out = csv.writer(stream)
        out.writerow('seed mode truth decoy ticks method pred confidence online matched'.split())
        for m,mode in enumerate(MODES):
            stats[mode] = {}
            for j,name in enumerate(NAMES):
                r = online[:,m,j]
                stats[mode][name] = dict(forced=int(err[:,m,j].sum()),matched_wrong=int(wrong[:,m,j].sum()),
                                          released=int(r.sum()),wrong=int((r*err[:,m,j]).sum()),
                                          decoy=int((pred[:,m,j]==k).sum()))
                out.writerows(zip(np.arange(base,base+len(y)),[mode]*len(y),y,k,(2**obs[1][m::3]).sum(1),
                                  [name]*len(y),pred[:,m,j],c[:,m,j],r.astype(int),kept[:,m,j].astype(int)))
    gain = {name:ci(wrong[:,2,j]-wrong[:,2,-1]) for j,name in enumerate(NAMES[:-1])}
    gap = err[:,2]-err[:,1]
    gain['gap_vs_b34'] = ci(gap[:,3]-gap[:,-1])
    stats['saved'] = gain
    stats['passed'] = all(gain[key][1]>0 for key in ('dp','cubic','ridge','gap_vs_b34'))
    np.savez_compressed(ROOT/f'sensor{base}.npz',ticks=obs[1],points=obs[2])
    (ROOT/f'{base}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(base,gain,flush=True)
    for m in MODES:
        print(m,[(v['forced'],v['matched_wrong'],v['wrong'],v['released']) for v in stats[m].values()])


if __name__=='__main__':
    torch.set_num_threads(2)
    models = train()
    old = previous()
    _,c = infer(observe(load(800000),800000),models,old)
    cuts = np.sort(c.reshape(-1,len(NAMES)),axis=0)[35:37].mean(0)
    (ROOT/'cuts.json').write_text(json.dumps(dict(zip(NAMES,cuts)),indent=2)+'\n')
    for base in (900000,1000000):
        evaluate(base,models,old,cuts)
