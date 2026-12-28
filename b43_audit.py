"""Post hoc decomposition of routing failure and a matched linear-risk control."""
from b432 import IDS,ROOT,json,np,torch,interval,EXPERTS
from b432_fit import TRAIN,dev,observe


def audit():
    torch.set_num_threads(2)
    x,p,e,t,ok,_ = dev(TRAIN)
    mu = x[ok].mean(0)
    sd = x[ok].std(0).clip(min=.05)
    z = np.column_stack([np.ones(ok.sum()),((x[ok]-mu)/sd).clip(-6,6)])
    reg = 10*np.eye(z.shape[1])
    reg[0,0] = 0
    w = np.linalg.solve(z.T@z+reg,z.T@e[ok])
    predictions = []
    for j in IDS:
        with np.load(ROOT/f'run{j:02d}.npz') as f:
            u,p,_,valid,_ = observe(f['restored'])
        score = ((u-mu)/sd).clip(-6,6)@w[1:]+w[0]
        pred = p[np.arange(len(p)),score.argmin(1)]
        predictions.append(np.where(valid,pred,-1).reshape(-1,4))
    with np.load(ROOT/'follow_policy.npz') as f:
        b = {k:f[k] for k in f.files}
    np.savez_compressed(ROOT/'audit.npz',control=predictions,mu=mu,sd=sd,w=w)
    valid = b['common'][:,:,None]
    y = b['truth'][:,:,None]
    errors = (b['router']!=y)&valid
    linear = (np.stack(predictions)!=y)&valid
    none = np.stack([b[k]!=y for k in EXPERTS]).all(0)&valid
    dp_ok = b['fitted']==y
    report = {}
    for name,s in [('all',slice(None)),('cycloid',slice(12)),('slow',slice(12,24)),('mix',slice(24,None))]:
        err = errors[s]
        impossible = none[s]
        assert (impossible<=err).all()
        report[name] = dict(errors=int(err.sum()),available_correct=int((err&~impossible).sum()),
                           all_candidates_wrong=int(impossible.sum()),fitted_dp_could_fix=int((impossible&dp_ok[s]).sum()),
                           persistent_all_wrong=int(impossible.all(2).sum()),
                           wrong_every_draw_despite_alternative_each_time=int((err.all(2)&~impossible.any(2)).sum()),
                           linear_selector=int(linear[s].sum()),
                           saved=interval((linear[s].astype(int)-err).sum((1,2))))
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    audit()
