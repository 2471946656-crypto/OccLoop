"""Validate the primary trios counts from unordered records with a separate implementation."""
import argparse
from itertools import permutations
from pathlib import Path
import json
import numpy as np
from b453_trios import PATH,ROOT,read,PRIMARY,load
from b452_policy import branch


def audit_one(raw,trial,cfg,mask,expected):
    # Independent scalar order mapping, with the same documented random tie priority.
    rng = np.random.default_rng([45302,1,trial])
    tie = rng.random((1080,50,3)).argsort(-1).argsort(-1)
    frames = [0,1,2,3,4,41,42,43,44,45,16,29]
    orders = list(permutations(range(3)))
    data,labels,naive = [],[],[]
    for i in np.flatnonzero(mask):
        obs = []
        identity = []
        for j in frames:
            x = raw[50*i+j]
            idx = sorted(range(3),key=lambda t:(x[t,0],x[t,1],tie[i,j,t]))
            obs.append(x[idx])
            identity.append(idx)
        data.append(obs)
        labels.append(orders.index(tuple(identity[4].index(k) for k in identity[5])))
        path = [0,1,2]
        for a,b in [(4,10),(10,11),(11,5)]:
            match = min(orders,key=lambda order:np.square(obs[a]-obs[b][list(order)]).sum())
            path = [path[match.index(j)] for j in range(3)]
        naive.append(orders.index(tuple(path)))
    est = []
    for part in np.array_split(np.array(data),15):
        result = branch(part,cfg,True)
        energy = result['energy'][:,:,3]/cfg['norm'][:,3]
        one,two,joint = energy.T
        selected = np.where(joint<=2*(.1+np.minimum(one,two)),2,(two<one).astype(int))
        est.extend([(result['dp'][i,j,3],result['net'][i,j]) for i,j in enumerate(selected)])
    dp,net = np.array(est).T
    errors = dict(classical=dp!=labels,speed=np.array(naive)!=labels)
    assert (net!=labels).sum()==expected['errors'][PRIMARY]
    for key,error in errors.items():
        assert error.sum()==expected['errors'][key]
        assert ((net==labels)&error).sum()==expected[key+'_rescue']
        assert ((net!=labels)&~error).sum()==expected[key+'_harm']
    np.testing.assert_array_equal(np.bincount(np.array(labels),minlength=6).sum(),972)


def sign(values):
    # Dictionary of reachable signed sums and integer multiplicities.
    mass = {0:1}
    for v in values:
        nxt = {}
        for x,c in mass.items():
            for new in (x-v,x+v):
                nxt[new] = nxt.get(new,0)+c
        mass = nxt
    return sum(c for x,c in mass.items() if abs(x)>=abs(sum(values)))/2**len(values)


def main(path):
    cfg = load()[0]['centered']
    report = json.loads((ROOT/'results.json').read_text(encoding='utf8'))
    for trial,raw in enumerate(read(path,False)):
        mask = np.random.default_rng([45301,1,trial]).permutation(1080)<972
        audit_one(raw,trial,cfg,mask,report['recorded']['trials'][trial])
    for test in report['tests']:
        assert test['p']==sign(test['per_trial'])
    print('12 trials, 11664 groups, model, gate DP, displacement rule and paired tests verified')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,default=PATH)
    main(ap.parse_args().archive)
