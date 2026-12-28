"""Locked lists, reliability curves and sensitivity to retaining only one draw per job."""
from b40 import ROOT,np,json,P,R,data,interval
from b402_bank import EXTRA


def audit():
    results = {}
    for name,ids in [('A',[j for j in EXTRA if (j//2)%2==0]),('B',[j for j in EXTRA if (j//2)%2])]:
        _,e,_ = data(ids)
        g = e[:,:,0].astype(int)-e[:,:,1]
        with np.load(ROOT/f'follow{name}.npz') as f:
            common = f['common']
            act = f['b402']
            q,p = f['cal_probs'],f['raw_probs']
            pred = q[:,0]-q[:,1]
            selected = g*act[:,None]*common[:,None]
            one = selected[::P,0].reshape(len(ids),160).sum(1)
            per_draw = selected.reshape(-1,P,R).sum(0)
            value = g[common].mean(1)
            positive = (g[common].reshape(-1,2,8).sum(2)>0).mean(1)
            scores = {}
            for k,pr in [('raw',p[common]),('calibrated',q[common])]:
                net = pr[:,0]-pr[:,1]
                scores[k] = dict(corr=float(np.corrcoef(net,value)[0,1]),
                                 rmse=float(np.sqrt(np.mean((net-value)**2))),
                                 positive_bins=[])
                for i in range(10):
                    m = (pr[:,3]>=i/10)&(pr[:,3]<(i+1)/10)
                    if m.any():
                        scores[k]['positive_bins'].append([i,int(m.sum()),float(pr[m,3].mean()),float(positive[m].mean())])
            results[name] = dict(single_draw_saved=interval(one),per_draw_saved=per_draw.tolist(),
                                 draws_better=int((per_draw>0).sum()),scores=scores,
                                 net_bins=[])
            for lo,hi in zip([-1,-.1,0,.02,.05,.1],[-.1,0,.02,.05,.1,1]):
                m = (pred>=lo)&(pred<hi)&common
                if m.any():
                    results[name]['net_bins'].append([lo,hi,int(m.sum()),float(pred[m].mean()),float(g[m].mean())])
            print(name,results[name]['single_draw_saved'],results[name]['draws_better'],scores['calibrated']['corr'],
                  scores['raw']['rmse'],scores['calibrated']['rmse'],results[name]['net_bins'])
    (ROOT/'audit.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    audit()
