"""Prospective follow-up. Thresholds are read from the locked calibration artifact."""
from b40 import ROOT,torch,choose,json,data,np,prior_model,interval,csv,P,R,probs
from b402_fit import restore,classify,policy
from b402_bank import EXTRA
from b40_noise import generate


def config():
    info = json.loads((ROOT/'calibration.json').read_text())
    rule = json.loads((ROOT/'tree.json').read_text())
    floor,penalty = json.loads((ROOT/'thresholds.json').read_text())[0][2:4]
    return info,rule,floor,penalty


@torch.no_grad()
def schedule(x):
    info,rule,floor,penalty = config()
    acts,p,q,spread = choose(restore(),info,x)
    single = torch.stack([probs(m(torch.Tensor(x))) for m in restore('single.pt')]).mean(0).numpy()
    acts.update(tree=classify(x,rule),single=(single[:,0]>single[:,1]).astype(int),
                b402=policy(q,spread,floor,penalty))
    return acts,p,q,spread,single


def diagnostics(e,keep,gain,q,p):
    halves = gain.reshape(len(gain),2,R//2).sum(2)
    first = halves[:,0]>0
    scores = {}
    for key,val in [('raw',p),('cal',q)]:
        a = val[keep]
        t = np.stack([gain==1,gain==-1,gain==0],2).mean(1)
        cat = ((a[:,:3]**2)-2*a[:,:3]*t).sum(1)+1
        brier = ((a[:,3,None]-(halves>0))**2).mean(1)
        scores[key] = [float(cat.mean()),float(brier.mean())]
    return dict(half_corr=float(np.corrcoef(halves.T)[0,1]),positive=int(first.sum()),
                repeated=int((halves[first,1]>0).sum()),single_repeat=float((gain[gain[:,0]>0,1]>0).mean()),
                half2_net=int(halves[first,1].sum()),scores=scores)


def main():
    torch.set_num_threads(2)
    report = {}
    with (ROOT/'follow.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('bank run seed pilot common method tick errors rescued harmed predicted'.split())
        for name,ids in [('A',[j for j in EXTRA if (j//2)%2==0]),('B',[j for j in EXTRA if (j//2)%2])]:
            x,e,seed = data(ids)
            with np.load(ROOT/'follow_release.npz') as r:
                keep = np.repeat(np.concatenate([r[str(j)] for j in ids]),P)
            actions,p,q,spread,single = schedule(x)
            ticks,other = prior_model(ids,x)
            actions['b392'] = ticks-5
            stats,losses = {},{}
            for key,v in actions.items():
                err = np.where(v[:,None]==0,e[:,:,0],np.where(v[:,None]==1,e[:,:,1],other))
                plus = (e[:,:,0]&~err).sum(1)
                minus = (~e[:,:,0]&err).sum(1)
                losses[key] = (keep*err.sum(1)).reshape(len(ids),-1).sum(1)
                val = single if key=='single' else p if key=='raw' else q
                est = R*(val[:,0]-val[:,1])*(v==1)
                valid = key in ('b402','raw','calibrated','single','selective')
                diff = ((plus-minus)*keep).reshape(-1,P).sum(1)
                stats[key] = dict(errors=int(losses[key].sum()),all_errors=int(err.sum()),
                                  switches=int((v[keep]!=0).sum()),help=int(plus[keep].sum()),
                                  harm=int(minus[keep].sum()),estimated=float(est[keep].sum()) if valid else None,
                                  better_jobs=int((diff>0).sum()),worse_jobs=int((diff<0).sum()))
                out.writerows(zip([name]*len(x),np.repeat(ids,160*P),seed,np.tile(np.arange(P),len(seed)//P),
                                  keep.astype(int),[key]*len(seed),v+5,err.sum(1),plus,minus,est if valid else ['']*len(x)))
            stats['saved'] = {key:interval(v-losses['b402']) for key,v in losses.items() if key!='b402'}
            stats['passed'] = all(stats['saved'][k][1]>0 for k in ('fixed','geometry'))
            gain = e[keep,:,0].astype(int)-e[keep,:,1]
            stats['repeat'] = diagnostics(e,keep,gain,q,p)
            stats['released_jobs'] = int(keep.sum()//P)
            stats['released_trials'] = int(keep.sum()*R)
            report[name] = stats
            np.savez_compressed(ROOT/f'follow{name}.npz',seed=seed,common=keep,raw_probs=p,cal_probs=q,
                                single_probs=single,spread=spread,other_errors=other,**actions)
            print(name,stats['b402'],stats['saved'],stats['repeat'])
    (ROOT/'follow.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    for j in EXTRA:
        if not (ROOT/f'noise{j}.npz').exists():
            generate(j)
    main()
