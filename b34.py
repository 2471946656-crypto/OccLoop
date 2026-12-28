"""B34 blind soft gate with per-scene release after the fifth exit frame."""
from b33 import torch, nn, F, Memory, encode, release, csv, json
from b33_dp import smooth
from b34_bank import np, ROOT, BANKS

NAMES = ('dp','gru','equal','gate')


def load(base):
    rows = []
    for path in sorted(ROOT.glob(f'{base}_*.npz')):
        with np.load(path) as f:
            rows.append([f[k] for k in ('seed','observed','centers','label')])
    seeds,obs,x,y = map(np.concatenate,zip(*rows))
    np.testing.assert_array_equal(seeds,np.arange(base,base+(1200 if base==460000 else 600)))
    return obs[...,:2].mean(2).astype(float),x,y.astype(int)


def sensor(x,lost,seed,transfer=False):
    rng = np.random.default_rng(seed)
    n = len(x)
    noise = rng.normal(size=(n,5,3,2))
    sigma = rng.uniform(.012,.036,n) if transfer else rng.uniform(.004,.028,n)
    drift = rng.uniform(-1,1,(n,2))*(.055 if transfer else .025)
    start = rng.integers(6-lost,size=n)
    slot = np.arange(5)-start[:,None]
    mask = (slot<0)|(slot>=lost)
    obs = x[:,::2]+noise*sigma[:,None,None,None]+np.linspace(0,1,5)[None,:,None,None]*drift[:,None,None]
    ticks = np.broadcast_to(np.arange(0,9,2),mask.shape)[mask].reshape(n,-1)
    return ticks,obs[mask].reshape(n,5-lost,3,2)


def standard(s):
    return (s-s.mean(1,keepdims=True))/s.std(1,keepdims=True).clip(.001)


def margin(s):
    return np.diff(np.sort(s)[:,-2:],axis=1).ravel()


@torch.no_grad()
def evidence(net,z,t,p):
    d = -smooth(z,t,p)
    scores,scale = net(encode(z,t,p,np.full(len(z),.018))[0])
    m = scores.numpy()
    a,b = standard(d),standard(m)
    # Sensor residual proxy from the common vertical displacement of three centers.
    residual = p[...,1].mean(2)-.59*(t/8-.5)
    features = np.column_stack([np.log1p(-d.max(1)),np.log1p(margin(d)),np.log1p(margin(m)),
                                margin(a),margin(b),margin(a+b),(a*b).mean(1),
                                d.argmax(1)==m.argmax(1),scale.mean((1,2)).numpy()*10,
                                abs(residual).mean(1)*30,residual.std(1)*30,
                                *[(t==j).any(1) for j in range(0,9,2)]])
    return torch.Tensor(features),torch.Tensor(a),torch.Tensor(b),d,m


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(16,24),nn.Tanh(),nn.Linear(24,12),nn.Tanh())
        self.out = nn.Linear(12,2)

    def forward(self,f,a,b):
        logits = self.out(self.body(f))
        w = logits[:,0:1].sigmoid()
        score = (w*a+(1-w)*b)*(.2+F.softplus(logits[:,1:2]))
        return score,w[:,0]


def memory():
    net = Memory()
    net.load_state_dict(torch.load('b33/weights.pt',weights_only=True)[0])
    return net.eval()


def train(net):
    z,x,y = load(BANKS[0])
    parts = [evidence(net,z,*sensor(x,j%3,3400000+j))[:3] for j in range(9)]
    f,a,b = map(torch.cat,zip(*parts))
    truth = torch.LongTensor(np.tile(y,len(parts)))
    gate = Gate()
    opt = torch.optim.AdamW(gate.parameters(),lr=.006)
    for _ in range(60):
        for i in torch.randperm(len(f)).reshape(-1,300):
            score,_ = gate(f[i],a[i],b[i])
            loss = F.cross_entropy(score,truth[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(gate.state_dict(),ROOT/'gate.pt')
    return gate.eval()


@torch.no_grad()
def predict(net,gate,z,t,p):
    f,a,b,d,m = evidence(net,z,t,p)
    score,w = gate(f,a,b)
    equal = standard(d)+standard(m) if t.shape[1]<5 else d
    scores = (d,m,equal,score.numpy())
    conf = (margin(d),torch.tensor(m).softmax(1).amax(1).numpy(),margin(equal),
            score.softmax(1).amax(1).numpy())
    return np.stack([s.argmax(1) for s in scores],1),np.stack(conf,1).astype(float),w.numpy()


def calibrate(net,gate):
    z,x,_ = load(BANKS[1])
    cuts = []
    for lost in range(3):
        _,c,_ = predict(net,gate,z,*sensor(x,lost,BANKS[1]))
        s = np.sort(c,axis=0)
        cuts.append((s[59]+s[60])/2)
    (ROOT/'cuts.json').write_text(json.dumps(np.array(cuts).tolist(),indent=2)+'\n')
    return np.array(cuts)


def bounds(wrong,keep):
    rng = np.random.default_rng(34)
    delta = []
    for _ in range(50):
        ids = rng.integers(len(keep),size=(200,len(keep)))
        risk = wrong[ids].sum(1)/keep[ids].sum(1)
        delta.append(risk[:,:3]-risk[:,3:])
    return np.percentile(np.concatenate(delta),[1.25,98.75],axis=0).T


def evaluate(base,net,gate,cuts):
    z,x,y = load(base)
    report = {}
    raw = {}
    with (ROOT/f'{base}.csv').open('w',newline='') as stream:
        out = csv.writer(stream)
        out.writerow('seed lost ticks truth dp_weight method pred confidence released'.split())
        for lost in (2,1,0):
            t,p = sensor(x,lost,base,base==490000)
            pred,c,w = predict(net,gate,z,t,p)
            raw[f't{lost}'],raw[f'p{lost}'] = t,p
            keep = c>=cuts[lost]
            error = pred!=y[:,None]
            wrong = keep&error
            ci = bounds(wrong,keep)
            row = {'mean_dp_weight':float(w.mean())}
            for j,name in enumerate(NAMES):
                row[name] = dict(released=int(keep[:,j].sum()),wrong=int(wrong[:,j].sum()),
                                 risk=float(wrong[:,j].sum()/keep[:,j].sum()),forced=int(error[:,j].sum()),
                                 offline_wrong=int((release(c[:,j])&error[:,j]).sum()))
                if j<3:
                    row[name]['risk_minus_gate_ci'] = ci[j].tolist()
                out.writerows(zip(np.arange(base,base+len(y)),[lost]*len(y),(2**t).sum(1),y,w,
                                  [name]*len(y),pred[:,j],c[:,j],keep[:,j].astype(int)))
            row['passed'] = bool(keep[:,3].mean()>=.85 and (ci[[0,2],0]>0).all())
            report[lost] = row
            print(base,lost,row if lost==2 else [(row[k]['wrong'],row[k]['released']) for k in NAMES],flush=True)
    np.savez_compressed(ROOT/f'sensor{base}.npz',**raw)
    (ROOT/f'{base}.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    torch.manual_seed(34)
    torch.set_num_threads(2)
    net = memory()
    gate = train(net)
    cuts = calibrate(net,gate)
    for base in BANKS[2:]:
        evaluate(base,net,gate,cuts)
