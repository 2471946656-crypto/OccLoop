"""Fresh-seed challenge with a robust two-inlier hand-designed rule."""
from b06_run import OUT, dataset, cell, np, csv, json, P
from itertools import product


def robust(x, config):
    j,w,r,s = config
    return -(x[:,:,j]+w*(x[:,:,3]+r*x[:,:,4]+s*x[:,:,5]))


def replay():
    mode,seed,x,y = map(np.array,zip(*dataset(),*dataset("extra.zip")))
    val = (seed>=2000)&(seed<3000)
    grid = list(product([0,1],[.125,.25,.5,1,2,4,8],[0,.05,.1,.25,.5,1],[0,.05,.1,.25,.5,1]))
    cfg = max(grid,key=lambda c:(robust(x[val],c).argmax(1)==y[val]).sum())
    with np.load(OUT/'loop3.npz') as data:
        prob = cell.forward(list(data.values()),x[:,:,:6],3)[0]
    ok = prob.argmax(1)==y
    confidence = prob.max(1)
    # Require both validation strata to meet the target at one common threshold.
    def safe(t):
        for batch in ['regular','similar']:
            a = val & (mode==batch) & (confidence>=t)
            if a.sum()<10 or ok[a].mean()<.95:
                return False
        return True
    t = next((float(v) for v in np.unique(confidence[val]) if safe(v)),2.)
    take = confidence>=t
    orig = json.loads((OUT/'results.json').read_text())
    j,l,k,w = orig['settings']['geometry']
    pred = [(-x[:,:,j]-l*x[:,:,6]-w*x[:,:,k]).argmax(1),
            robust(x,cfg).argmax(1),prob.argmax(1)]
    stats = dict(config=cfg,threshold=t)
    with (OUT/'extra.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['batch','seed','truth','geometry','robust','loop3','confidence','accepted'])
        for row in zip(mode,seed,y,*pred,confidence,take.astype(int)):
            if row[1]>=5000:
                writer.writerow(row)
    for batch in ['regular','similar']:
        a = (seed>=5000)&(mode==batch)
        assert a.sum()==100
        delta = ok[a].astype(int)-(pred[1][a]==y[a])
        draws = np.random.default_rng(42).choice(delta,(10000,100))
        stats[batch] = dict(groups=[int((p[a]==y[a]).sum()) for p in pred],
            parts=[int((P[p[a]]==P[y[a]]).sum()) for p in pred],
            gain95=np.percentile(draws.mean(1),[2.5,97.5]).tolist(),
            accepted=int((take&a).sum()),wrong=int((take&a&~ok).sum()))
    (OUT/'extra.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    replay()
