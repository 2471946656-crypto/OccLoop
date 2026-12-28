"""Held-out release-matched comparison. No model decisions from aggregate test metrics."""
import json
import numpy as np

from b45_score import sign_p
from b452_grid import ROOT,SCENES,LAWS,file,design
from b452_fit import load,stacked
from b452_policy import report_actions,BRANCHES

COMPARISONS = [('shift','centered_correction','raw_correction'),
               ('both','model','classical'),('both','model','matched')]


def observed(x):
    n = len(x)
    pre = np.broadcast_to(x[:,None,None,:10],(n,len(SCENES),2,10,3,2))
    post = x[:,10:].reshape(n,len(SCENES),2,2,3,2)
    return np.concatenate([pre,post],axis=3).reshape(-1,12,3,2)


def execute(z,cfg,norm,choice):
    snapshot = stacked(observed(z),cfg)
    pred,aux = report_actions(snapshot,norm,choice['dp_index'],choice['model_index'])
    out = {k:v.reshape(len(z),len(SCENES),2) for k,v in {**pred,**aux}.items()}
    for k in BRANCHES:
        out[k+'_union'] = snapshot[k]['union'].reshape(len(z),len(SCENES),2,6)
        out[k+'_energy'] = snapshot[k]['energy'].reshape(len(z),len(SCENES),2,3,7)
        out[k+'_hypotheses'] = snapshot[k]['dp'].reshape(len(z),len(SCENES),2,3,7)
    return out,list(pred)


def run(law,cfg,norm,choice,lock):
    rows = []
    for j in range(20):
        with np.load(file(law,j)) as f:
            for k in ('seed','keep'):
                np.testing.assert_array_equal(f[k],lock[law+'_'+k][j])
            out,names = execute(f['restored'],cfg,norm,choice)
            out.update({k:f[k] for k in ('seed','keep','uncertain','side','truth')})
            rows.append(out)
    data = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(ROOT/(law+'.npz'),**data)
    return data,names


def contrast(z,scene,a,b,seed):
    j = SCENES.index(scene)
    wrong,ref = [z[k][:,j]!=z['truth'][:,None] for k in (a,b)]
    delta = wrong.sum(1)-ref.sum(1)
    r = np.random.default_rng(seed)
    boot = np.concatenate([r.choice(delta,(1000,len(delta))).mean(1) for _ in range(20)])*50
    return dict(scene=scene,candidate=a,reference=b,diff_pp=float(delta.mean()*50),
                ci95_pp=np.quantile(boot,[.025,.975]).tolist(),p=sign_p(delta),
                saved=int((ref&~wrong).sum()),lost=int((wrong&~ref).sum()),
                carrier_wins=int((delta<0).sum()),carrier_losses=int((delta>0).sum()),
                persistent_diff=int(wrong.all(1).sum()-ref.all(1).sum()))


def counts(z,names):
    t = z['truth'][:,None]
    stats = dict(carriers=len(t),warnings=int(z['uncertain'].sum()))
    for j,c in enumerate(SCENES):
        entry = {}
        for k in names:
            a = z[k][:,j]
            wrong = a!=t
            ref = z['classical'][:,j]!=t
            entry[k] = dict(errors=int(wrong.sum()),persistent=int(wrong.all(1).sum()),
                 changed=int((a[:,0]!=a[:,1]).sum()),missing=int((a<0).sum()),
                 saves_vs_selected=int((ref&~wrong).sum()),harms_vs_selected=int((~ref&wrong).sum()))
        for k in ('classical_choice','model_choice'):
            choice = z[k][:,j]
            entry[k] = dict(both=int((choice==2).sum()),single=int((choice!=2).sum()))
            if c not in ('clean','shift'):
                entry[k]['dropped_fault'] = int((choice==1-z['side'][:,None]).sum())
                entry[k]['kept_only_fault'] = int((choice==z['side'][:,None]).sum())
        for k in BRANCHES:
            sets = z[k+'_union'][:,j]
            one = sets.sum(2)==1
            entry[k+'_sets'] = dict(single=int(one.sum()),empty=int((sets.sum(2)==0).sum()),
                         false_single=int(((sets.argmax(2)!=t)&one).sum()))
        candidates = np.stack([z[k][:,j] for k in names],2)
        # Additional diagnostic including every raw and centered DP branch and anisotropy.
        full = np.concatenate([candidates]+[z[k+'_hypotheses'][:,j].reshape(len(t),2,-1)
                                             for k in BRANCHES],axis=2)
        entry['reported_oracle_errors'] = int((candidates!=t[:,:,None]).all(2).sum())
        entry['full_oracle_errors'] = int((full!=t[:,:,None]).all(2).sum())
        stats[c] = entry
    return stats


def main():
    cfg,norm,choice = load()
    lock = design()
    with np.load(ROOT/'design.npz') as f:
        for k,v in lock.items():
            np.testing.assert_array_equal(v,f[k])
    results = {}
    for law in LAWS:
        data,names = run(law,cfg,norm,choice,lock)
        released = {k:v[data['keep']] for k,v in data.items()}
        assert len(released['seed'])==360
        comps = [contrast(released,*args,seed=45205+i) for i,args in enumerate(COMPARISONS)]
        if law=='W':
            prev = 0.
            for i,comp in enumerate(sorted(comps,key=lambda x:x['p'])):
                prev = min(1.,max(prev,(len(comps)-i)*comp['p']))
                comp.update(holm=prev)
        results[law] = dict(released=counts(released,names),all=counts(data,names),comparisons=comps)
        print(law,[(t['saved'],t['lost']) for t in comps],flush=True)
    (ROOT/'results.json').write_text(json.dumps(results,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
