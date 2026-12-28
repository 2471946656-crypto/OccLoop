"""Independent rollout audit for the locked two-observation policy."""
from b39 import (ROOT,torch,np,json,csv,Value,actions,features,forecast,restore,load,
                 interval,dp,confidence,release)
from b392_train import conservative
from b392_bank import EXTRA


def gain_models():
    nets = []
    for state in torch.load(ROOT/'gain.pt',weights_only=True):
        m = Value(len(state['mean']),len(state['net.4.bias']))
        m.load_state_dict(state)
        nets.append(m.eval())
    return nets


def common_list(j):
    idx = np.random.default_rng(392000+j).permutation(160)
    return np.isin(np.arange(160),idx[:144])


def schedule(entry,pilot):
    plans,ref,_ = actions(2)
    t = plans[0][0]
    _,col,cut,left,right = json.loads((ROOT/'stump.json').read_text())
    f = features(entry,pilot,t)[1]
    chosen,probs = conservative(gain_models(),f,ref)
    original = forecast(restore(2),entry,pilot,t)[1].argmin(1)
    return dict(fixed=np.full(len(entry),ref),geometry=np.where(f[:,col]<=cut,left,right),
                original=original,conservative=chosen),probs


def evaluate():
    torch.set_num_threads(2)
    plans,ref,norm = actions(2)
    report = {}
    with (ROOT/'follow.csv').open('w',newline='') as file:
        out = csv.writer(file)
        out.writerow('bank run seed method second truth pred confidence common own fixed_list'.split())
        for bank,ids in [('A',[j for j in EXTRA if (j//2)%2==0]),('B',[j for j in EXTRA if (j//2)%2])]:
            common = np.concatenate([common_list(j) for j in ids])
            z,x,y,seed = load(ids)
            i = np.arange(len(seed))
            methods,prob = schedule(z[:,:5],x[:,plans[0][0]])
            costs = np.stack([dp(z,x,p) for p in plans],1)
            results,losses = {},{}
            for key,act in methods.items():
                cost = costs[i,act]
                conf = confidence(cost,norm)
                own = np.concatenate([release(v) for v in conf.reshape(-1,160)])
                if key=='fixed':
                    fixed = own
                pred = cost.argmin(1)
                err = pred!=y
                if key=='fixed':
                    before = err
                losses[key] = np.array([err&common,err&own,err&fixed,err],int)
                results[key] = dict(zip(['common','own','fixed_list','forced'],losses[key].sum(1).tolist()))
                results[key].update(switches=int((act!=ref).sum()),rescued=int((before&~err).sum()),
                                    harmed=int((~before&err).sum()))
                out.writerows(zip([bank]*len(i),np.repeat(ids,160),seed,[key]*len(i),np.array(plans)[act,1],
                                  y,pred,conf,common.astype(int),own.astype(int),fixed.astype(int)))
            p,q = np.split(prob.mean(0),2,axis=-1)
            act = methods['conservative']
            mask = act!=ref
            results['forecast'] = dict(help=float(p[i,act][mask].sum()),harm=float(q[i,act][mask].sum()))
            results['saved'] = {key:[interval(v.reshape(-1,160).sum(1)) for v in (loss-losses['conservative'])]
                                for key,loss in losses.items() if key!='conservative'}
            results['passed'] = all(results['saved'][key][0][1]>0 for key in ('fixed','geometry'))
            np.savez_compressed(ROOT/f'follow{bank}.npz',seed=seed,plans=plans,truth=y,measurements=x,
                                costs=costs,forecast=prob,common=common,**methods)
            report[bank] = results
            print(bank,results)
    (ROOT/'follow.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    evaluate()
