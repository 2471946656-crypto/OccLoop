"""Tune on B40 calibration only. Training controls never see new test outcomes."""
from b40 import (np,json,torch,Value,ROOT,TRAIN,CAL,data,choose,fit,P,R)


def restore(file='models.pt'):
    nets = []
    for state in torch.load(ROOT/file,weights_only=True):
        net = Value(len(state['mean']),4)
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets


def tree(x,g,depth=3):
    if not depth or len(x)<200:
        return int(g.mean()>0)
    best = 0.
    field = None
    for k in range(37,x.shape[1]):
        for t in np.quantile(x[:,k],np.arange(.1,1,.1)):
            left = x[:,k]<=t
            if min(left.sum(),(~left).sum())<80:
                continue
            reduction = left.mean()*(1-left.mean())*(g[left].mean()-g[~left].mean())**2
            if reduction>best:
                field,best = (k,float(t),left),reduction
    if field is None:
        return int(g.mean()>0)
    k,t,left = field
    return [k,t,tree(x[left],g[left],depth-1),tree(x[~left],g[~left],depth-1)]


def classify(x,node):
    if isinstance(node,int):
        return np.full(len(x),node)
    k,t,a,b = node
    return np.where(x[:,k]<=t,classify(x,a),classify(x,b))


def policy(q,spread,floor,penalty):
    return ((q[:,0]-q[:,1]>penalty*spread)&(q[:,3]>=floor)).astype(int)


def tune():
    x,e,_ = data(CAL)
    info = json.loads((ROOT/'calibration.json').read_text())
    _,_,q,spread = choose(restore(),info,x)
    g = (e[:,:,0].astype(int)-e[:,:,1]).sum(1)
    rows = []
    for floor in range(11):
        for penalty in (0,.5,1,2):
            act = policy(q,spread,floor/20,penalty)
            totals = (g*act).reshape(len(CAL),-1).sum(1)
            groups = [totals[(np.array(CAL)//2)%2==v] for v in (0,1)]
            bound = min(float(a.mean()-a.std(ddof=1)/np.sqrt(len(a))) for a in groups)
            rows.append([bound,int(act.sum()),floor/20,penalty,totals.tolist()])
    rows.sort(key=lambda row:(-row[0],row[1]))
    (ROOT/'thresholds.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows[:2],flush=True)


def controls():
    x,e,_ = data(TRAIN)
    g = e[:,:,0].astype(int)-e[:,:,1]
    (ROOT/'tree.json').write_text(json.dumps(tree(x,g.mean(1)),indent=2)+'\n')
    single = g[:,0]
    target = np.column_stack([single==1,single==-1,single==0,single==1]).astype(float)
    nets = [fit(x,target,s) for s in (40,41,42)]
    torch.save([net.state_dict() for net in nets],ROOT/'single.pt')


if __name__=='__main__':
    torch.set_num_threads(2)
    tune()
    controls()
