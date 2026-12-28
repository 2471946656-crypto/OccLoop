"""B42.2 held-out comparison. Common cameras, schedule, detections and masks."""
from b422_fit import np,ROOT,json,bank,flatten,two,torch,logits
from b422_bank import RUNS
from b39 import interval


def dp(c):
    z,a,b,ok = flatten(c)
    pred = two(z,a,b,3,5).argmin(1)
    return np.where(ok,pred,-1)


def compare(c,model):
    x,ok = bank(c)
    data = torch.tensor(x)/torch.Tensor(model['scale'])
    best = torch.Tensor(model['selected']['w'])
    out = {}
    for k,w in [('learned',best),('untrained',torch.ones_like(best))]:
        out[k] = logits(data,w).argmax(1).numpy()
    # Fixed physical controls. Same candidate space, no outcome labels.
    for name,cols in [('cubic',[3,5]),('smooth',[4,5]),('phase',[5,8,10]),('linear',[2,5])]:
        out[name] = x[:,:,:,cols].sum(3).min(2).argmin(1)
    out['hard_min'] = (data@best).amin(2).argmin(1).numpy()
    return {k:np.where(ok,p,-1) for k,p in out.items()}


def evaluate():
    torch.set_num_threads(2)
    model = json.loads((ROOT/'weights.json').read_text())
    rows = []
    for j in RUNS:
        with np.load(ROOT/f'follow{j:02d}.npz') as f:
            c = f['restored']
            pred = dict(original=dp(f['centers']),split=dp(c),joint=dp(f['joint']),**compare(c,model))
            rows.append(dict(seed=f['seed'],common=f['common'],truth=f['truth'],
                             **{k:v.reshape(-1,4) for k,v in pred.items()}))
    allrows = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(ROOT/'follow_policy.npz',**allrows)
    keep = allrows['common']
    result,losses = {},{}
    err = {k:allrows[k]!=allrows['truth'][:,:,None] for k in pred}
    for k,e in err.items():
        losses[k] = (e*keep[:,:,None]).sum((1,2))
        delta = err['split'].astype(int)-e
        result[k] = dict(errors=int(e[keep].sum()),failed=int((allrows[k][keep]<0).sum()),
                         first=int(e[keep,0].sum()),rescued_vs_split=int((delta[keep]>0).sum()),
                         harmed_vs_split=int((delta[keep]<0).sum()),all_errors=int(e.sum()))
    report = dict(released=int(keep.sum()),trials=int(keep.sum()*4),results=result,
                  perception=interval(losses['original']-losses['split']),
                  saved={k:interval(v-losses['learned']) for k,v in losses.items() if k!='learned'})
    report['perception_passed'] = report['perception'][1]>0
    report['association_passed'] = all(report['saved'][k][1]>0 for k in
                                        ('split','cubic','smooth','phase','linear','untrained'))
    print(report)
    (ROOT/'follow.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    evaluate()
