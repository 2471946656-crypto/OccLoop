"""Can past trust predict today's trust? Labels are restricted to scoring."""
from b37 import (ROOT,np,torch,NAMES,SCENES,episodes,observations,signals,restore,
                 temporal,release,ci,csv,json)
from b372_bank import EXTRA


def use_history(w):
    gain = 0.
    values = []
    for i,now in enumerate(w):
        prior = w[max(0,i-9):i].mean() if i else .55
        gain = .9*gain+(.55-now)**2-(prior-now)**2
        values.append(gain)
    values = np.array(values)
    return (np.arange(len(w))>=4)&(values>.02),values


def audit(rows,merged=False):
    err,matched,chosen,gain = map(np.stack,zip(*rows))
    total = err.sum(1)
    result = {}
    for i,key in enumerate((*NAMES,'b372')):
        result[key] = dict(errors=int(total[:,i].sum()),wrong90=int(matched[:,:,i].sum()),
                           saved=ci(total[:,i]-total[:,-1]))
    adv = err[:,:,9].astype(int)-err[:,:,8].astype(int)
    # Never join the tail of one stationary stream to the other.
    mask = np.ones_like(adv,dtype=bool)
    mask[:,-1] = False
    if merged:
        mask[:,39] = False
    next_adv = np.roll(adv,-1,axis=1)
    result['utility'] = dict(retained=int(chosen.sum()),helped=int(((adv==1)&chosen).sum()),
                             harmed=int(((adv==-1)&chosen).sum()),
                             skipped_help=int(((adv==1)&~chosen).sum()),
                             avoided_harm=int(((adv==-1)&~chosen).sum()),
                             lag_correlation=float(np.corrcoef(gain[mask],next_adv[mask])[0,1]))
    return result


def main():
    torch.set_num_threads(2)
    experts,nets,cal = restore()
    rows = {key:[] for key in SCENES}
    with (ROOT/'follow.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('run scene step seed truth method pred confidence matched gain history'.split())
        for j in EXTRA:
            obs,y,seed,_ = observations(j)
            raw = signals(obs,experts)
            for key,idx in zip(SCENES,episodes(j)):
                pred,c,trace = temporal(tuple(a[idx] for a in raw),nets,cal['coeff'])
                use,gain = use_history(trace[:,0])
                pick = np.where(use,8,9)
                n = len(idx)
                pred = np.column_stack([pred,pred[np.arange(n),pick]])
                c = np.column_stack([c,c[np.arange(n),pick]])
                err = pred!=y[idx,None]
                keep = np.apply_along_axis(release,0,c)
                rows[key].append((err,err&keep,use,gain))
                for i,name in enumerate((*NAMES,'b372')):
                    out.writerows(zip([j]*n,[key]*n,range(n),seed[idx],y[idx],[name]*n,
                                      pred[:,i],c[:,i],keep[:,i].astype(int),gain,use.astype(int)))
    rows['stable'] = [tuple(np.concatenate([x,y]) for x,y in zip(a,b))
                      for a,b in zip(rows['helpful'],rows['misleading'])]
    report = {k:audit(v,k=='stable') for k,v in rows.items()}
    for k,r in report.items():
        print(k,[r[m]['errors'] for m in (*NAMES,'b372')],r['rolling']['saved'],r['utility'])
    (ROOT/'follow.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
