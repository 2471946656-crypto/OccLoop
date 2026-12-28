"""Independent transfer of the pre-existing B42.2 weights. No training here."""
from b423_bank import ROOT,IDS,np
from b422 import json,dp,compare,interval,torch


def stats(b,part):
    keep = b['common'][part]
    truth = b['truth'][part]
    valid = {}
    for k in b:
        if k in ('seed','truth','common'):
            continue
        valid[k] = (b[k][part]!=truth[:,:,None])&keep[:,:,None]
    result = {}
    for k,err in valid.items():
        delta = err.astype(int)-valid['learned']
        result[k] = dict(errors=int(err.sum()),first=int(err[:,:,0].sum()),
                         saved=interval(delta.sum((1,2))),saved_first=interval(delta[:,:,0].sum(1)),
                         better=int((delta.sum(2)>0).sum()),worse=int((delta.sum(2)<0).sum()),
                         failed=int((b[k][part][keep]<0).sum()))
    return dict(released=int(keep.sum()),trials=int(keep.sum()*4),results=result,
                passed=all(result[k]['saved'][1]>0 for k in ('split','phase','smooth','cubic','untrained')))


def replay():
    torch.set_num_threads(2)
    model = json.loads((ROOT/'weights.json').read_text())
    rows = []
    for j in IDS:
        with np.load(ROOT/f'transfer{j}.npz') as f:
            z = f['restored']
            pred = dict(original=dp(f['centers']),split=dp(z),**compare(z,model))
            rows.append(dict(seed=f['seed'],truth=f['truth'],common=f['common'],
                             **{k:v.reshape(-1,4) for k,v in pred.items()}))
    b = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_array_equal(b['common'],np.load(ROOT/'transfer_lists.npz')['common'])
    np.savez_compressed(ROOT/'transfer_policy.npz',**b)
    family = (np.array(IDS)//2)%2
    report = {}
    for name,part in [('all',family>=0),('A',family==0),('B',family==1)]:
        r = stats(b,part)
        report[name] = r
        print(name,r['passed'],[(k,row['errors'],row['saved']) for k,row in r['results'].items()],flush=True)
    (ROOT/'transfer.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    replay()
