"""Fresh pixel replay and exhaustive path scoring without b457_policy or b457_score."""
from functools import lru_cache
from itertools import product
import json
import numpy as np
from b45_bank import render,extract
from b422_bank import fill
from b457_grid import P,STAMP,TICKS,ROOT,file,LAW,BLOCKS,D,V,EPS


@lru_cache(maxsize=4)
def orders(length):
    # Instead of pairs of temporal states, enumerate complete label paths.
    variants = np.array(list(product(range(6),repeat=length-1)))
    paths = np.column_stack([np.zeros(len(variants),int),variants])
    labels = (P[variants[:,-1]].argsort(1)[:,None]==P).all(2).argmax(1)
    by_label = np.stack([np.flatnonzero(labels==i) for i in range(6)])
    return P[paths],by_label


def costs(x,t):
    s = len(t)
    paths,group = orders(s)
    z = x[:,np.arange(s)[None,:,None],paths]
    dt = np.diff(t)
    step = np.diff(z,axis=2)
    speed = (np.square(step).sum((3,4))/dt).sum(2)
    change = np.diff(step/dt[None,None,:,None,None],axis=2)
    rough = (np.square(change).sum((3,4))/(dt[1:]+dt[:-1])).sum(2)
    return np.stack([a[:,group].min(2) for a in (speed,speed+.08*rough)],axis=1)


def scores(x,t):
    full = costs(x,t).argmin(2)
    trimmed = np.stack([costs(np.delete(x,i,axis=1),np.delete(t,i))
                        for i in range(1,len(t)-1)]).min(0).argmin(2)
    votes = np.zeros((len(x),6),int)
    for i in range(1,len(t)-1):
        use = [0,i,len(t)-1]
        got = costs(x[:,use],t[use])[:,0].argmin(1)
        votes[np.arange(len(x)),got] += 1
    primary = np.where(votes.max(1)*2>len(t)-2,votes.argmax(1),trimmed[:,1])
    return np.column_stack([full,trimmed,primary])


def choose(law,z,planned):
    use = np.array([0,2,3,4,6] if planned else [0,1,3,5,6])
    if law=='X':
        plus = z[0,use].copy()
        minus = z[1,use].copy()
        plus[3] = minus[3]
        minus[1] = plus[1]
        pair = np.stack([plus,minus])
        np.testing.assert_array_equal(pair[0,[0,1,3,4]],pair[1,[0,1,3,4]])
        yield 'two',use[[0,1,3,4]],np.delete(pair,2,1)
        yield 'three',use,pair
    else:
        yield 'clean',use,z[0,use][None]
        for v,name in [(1,'ghost'),(2,'spin')]:
            repeat = np.repeat(z[0,use][None],3,axis=0)
            for i in range(3):
                repeat[i,i+1] = z[v,use[i+1]]
            yield name,use,repeat


def replay(law):
    checks = dict(carriers=0,stereo_pairs=0,events=0,forced_decisions=0,
                  conditional_returned=0,conditional_premise_violations=0,
                  wrong_conditional_within_premises=0,identity_changes=0)
    with np.load(ROOT/(law+'.npz')) as f:
        results = {k:f[k] for k in f.files}
    for j in range(BLOCKS):
        with np.load(file(law,j)) as f:
            bank = {k:f[k] for k in f.files}
        ids = slice(20*j,20*j+20)
        for k in ['keep','seed']:
            np.testing.assert_array_equal(bank[k],results[k][ids])
        inputs = {}
        for i in range(20):
            row = {k:v[i] for k,v in bank.items()}
            h,q = row['hom'],row['poly'][:row['vertices']]
            raw = render(int(row['seed']),row['observed'].reshape(-1,3,3,2),
                         np.tile(TICKS,len(row['observed'])),np.zeros((2,2)),h,q)
            np.testing.assert_array_equal(raw,row['frames'].reshape(raw.shape))
            pts,valid = extract(raw,h,3)
            z = fill(pts,raw,h).reshape(row['restored'].shape)
            np.testing.assert_array_equal(z,row['restored'])
            assert np.isfinite(z).all()
            checks['carriers'] += 1
            checks['stereo_pairs'] += len(raw)
            refs = []
            for v,a in enumerate(row['actual']):
                # Independently align anchor slots by nearest real center.
                dist = np.linalg.norm(z[v,[0,-1],:,None]-a[[0,-1],None,:],axis=-1)
                entry,exit = dist.argmin(2)
                assert len(set(entry))==len(set(exit))==3
                refs.append(int(np.flatnonzero((P==entry.argsort()[exit]).all(1))[0]))
            np.testing.assert_array_equal(refs,row['truth'])
            if law=='X':
                assert refs[0]!=refs[1]
                checks['identity_changes'] += 1
                for p in [False,True]:
                    list(choose(law,row['frames'],p))
            for p in [False,True]:
                for name,tick,sets in choose(law,z,p):
                    key = ('planned_' if p else 'spread_')+name
                    np.testing.assert_array_equal(np.broadcast_to(refs,len(sets)),
                                                  results[key+'_label'][20*j+i])
                    if key not in inputs:
                        inputs[key] = (tick,[])
                    inputs[key][1].append(sets)
        for key,(tick,parts) in inputs.items():
            x = np.concatenate(parts)
            saved = results[key+'_pred'][ids].reshape(-1,6)
            comparison = np.concatenate([scores(x[i:i+12],STAMP[tick]) for i in range(0,len(x),12)])
            np.testing.assert_array_equal(comparison,saved[:,:5])
            checks['events'] += len(saved)
            checks['forced_decisions'] += 5*len(saved)
            if key.startswith('planned_') and key!='planned_two':
                ok = results[key+'_premise'][ids].reshape(-1)
                y = results[key+'_label'][ids].reshape(-1)
                checks['conditional_returned'] += int((saved[:,5]>=0).sum())
                checks['conditional_premise_violations'] += int((~ok).sum())
                checks['wrong_conditional_within_premises'] += int(((saved[:,5]!=y)&ok).sum())
    return checks


if __name__=='__main__':
    output = {}
    for law in LAW:
        output[law] = replay(law)
        print(law,output[law],flush=True)
    (ROOT/'recheck.json').write_text(json.dumps(output,indent=1)+'\n',encoding='utf8')
