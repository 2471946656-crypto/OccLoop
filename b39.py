"""Causal planner and separate retrospective paired rollout evaluation."""
from b39_dp import ROOT,TEST,np,load,dp,release,json
from b39_train import torch,actions,Value,features
import csv


def restore(k):
    nets = []
    for state in torch.load(ROOT/f'value{k}.pt',weights_only=True):
        m = Value(len(state['mean']),len(state['net.4.bias']))
        m.load_state_dict(state)
        nets.append(m.eval())
    return nets


@torch.no_grad()
def forecast(nets,entry,pilot,tick):
    inputs = features(entry,pilot,tick)
    return [net(torch.Tensor(x)).sigmoid().numpy() for net,x in zip(nets,inputs)]


def dispatch(z,x,plans,choice):
    # Evaluation of the selected plan only; no image outside the plan enters DP.
    scores = np.empty((len(z),6))
    for a in np.unique(choice):
        i = np.where(choice==a)[0]
        scores[i] = dp(z[i],x[i],plans[a])
    return scores


def infer(nets,z,x,plans):
    pilot = plans[0][0]
    _,risk = forecast(nets,z[:,:5],x[:,pilot],pilot)
    selection = risk.argmin(1)
    return selection,dispatch(z,x,plans,selection)


def confidence(scores,norm):
    best,second = np.sort(scores,axis=1)[:,:2].T
    gap = second-best
    return gap/(second+1e-10) if norm else gap


def interval(delta):
    draw = np.random.default_rng(39).choice(delta,(10000,len(delta))).sum(1)
    return [int(delta.sum()),*np.percentile(draw,[1.25,98.75]).tolist()]


def ranking(error,p):
    pairs = error[:,:,None]&~error[:,None,:]
    diff = p[:,:,None]-p[:,None,:]
    return float(np.mean((diff[pairs]>0)+.5*(diff[pairs]==0)))


def evaluate(k):
    plans,ref,norm = actions(k)
    nets = restore(k)
    with np.load(ROOT/f'train{k}.npz') as f:
        prior = f['prior']
    uniform = (2,6) if k==2 else (2,4,6)
    tick = plans[0][0]
    reports = {}
    with (ROOT/f'jobs{k}.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('bank run seed method ticks truth pred confidence release fixed_list predicted_gain'.split())
        for bank,ids in [('A',[j for j in TEST if (j//2)%2==0]),('B',[j for j in TEST if (j//2)%2])]:
            z,x,y,seeds = load(ids)
            n = len(y)
            i = np.arange(n)
            entry,risk = forecast(nets,z[:,:5],x[:,tick],tick)
            methods = dict(fixed=np.full(n,ref),prior=np.full(n,prior.argmin()),
                           random=np.random.default_rng(39).integers(len(plans),size=n),
                           entry=entry.argmin(1),adaptive=risk.argmin(1),uniform=np.full(n,len(plans)))
            # Only now compute counterfactual outcomes, for scoring only.
            all_plans = plans+[uniform]
            cost = np.stack([dp(z,x,p) for p in all_plans],1)
            errors = cost[:,:-1].argmin(2)!=y[:,None]
            keep,wrong,stats = {},{},{}
            for key,act in methods.items():
                score = cost[i,act]
                pred = score.argmin(1)
                conf = confidence(score,norm)
                keep[key] = np.concatenate([release(c) for c in conf.reshape(-1,160)])
                err = pred!=y
                wrong[key] = (err&keep[key]).astype(int)
                gain = risk[:,ref]-risk[i,act] if key=='adaptive' else ['']*n
                masks = (2**np.array(all_plans)[act]).sum(1)
                out.writerows(zip([bank]*n,np.repeat(ids,160),seeds,[key]*n,masks,y,pred,conf,
                                  keep[key].astype(int),keep['fixed'].astype(int),gain))
                stats[key] = dict(wrong=int(wrong[key].sum()),released=int(keep[key].sum()),
                                  forced=int(err.sum()),fixed_list=int((err&keep['fixed']).sum()))
            before,after = errors[:,ref],errors[i,methods['adaptive']]
            gains = before.astype(int)-after
            fixed_effect = interval((gains*keep['fixed']).reshape(-1,160).sum(1))
            saved = {key:interval((v-wrong['adaptive']).reshape(-1,160).sum(1)) for key,v in wrong.items()}
            stats['saved'] = saved
            stats['fixed_effect'] = fixed_effect
            stats['value'] = dict(predicted=float((risk[:,ref]-risk[i,methods['adaptive']]).sum()),
                                  actual=int(gains.sum()),rescued=int((gains>0).sum()),harmed=int((gains<0).sum()),
                                  switches=int((methods['adaptive']!=ref).sum()),
                                  oracle_rescuable=int((before&(~errors).any(1)).sum()),
                                  brier=float(((errors-risk)**2).mean()),prior_brier=float(((errors-prior)**2).mean()),
                                  ranking=ranking(errors,risk),prior_ranking=ranking(errors,np.broadcast_to(prior,errors.shape)))
            stats['passed'] = bool(saved['fixed'][1]>0 and gains.sum()>=0 and fixed_effect[0]>0)
            reports[bank] = stats
            np.savez_compressed(ROOT/f'rollout{k}{bank}.npz',seed=seeds,plans=all_plans,truth=y,measurements=x,
                                costs=cost,risk=risk,entry_risk=entry,**methods)
            print(k,bank,[(m,stats[m]['wrong'],stats[m]['forced']) for m in methods],saved['fixed'],
                  fixed_effect,stats['value'],flush=True)
    (ROOT/f'results{k}.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':
    torch.set_num_threads(2)
    for k in (2,3):
        evaluate(k)
