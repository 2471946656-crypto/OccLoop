"""Development tie audit, supplemental only. Never changes the locked tests."""
import json
import sys
import numpy as np
from b4514_grid import ROOT, LAWS, digest, save, npz
from b4514_packets import paths
from b4514_rank import selected, choose, METHODS


def locked():
    f = ROOT/'model.json'
    m = json.loads(f.read_text(encoding='utf-8'))
    c = m['shared']
    errors = min(o[-1] for o in c['options'])
    wins = [o for o in c['options'] if o[-1]==errors]
    measured = [i for i,o in enumerate(wins) if o[1]!=8]
    learned = [i for i,o in enumerate(wins) if o[1]==8]
    assert wins[0]==m['classical']['selected']==c['selected']
    return dict(model=digest(f),bases=c['bases'],ties=wins,classic=measured,fitted=learned,
                # Exact ties in a vote go to the first development winner.
                aggregates=['first_fitted','classic_vote','fitted_vote'])


def vote(answers,cols):
    n = np.sum(answers[...,cols],axis=-1)
    return np.where(2*n==len(cols),answers[...,cols[0]],(2*n>len(cols)).astype('i1'))


def main(task):
    f = ROOT/'ties.json'
    model = locked()
    if task=='lock':
        if list((ROOT/'bank').glob('test_*.npz')):
            raise RuntimeError('Lock first')
        save(f,model)
        print('tied costs',len(model['classic']),len(model['fitted']))
        return
    if task!='audit' or model!=json.loads(f.read_text(encoding='utf-8')):
        raise ValueError('Unexpected task or configuration')
    results,all_rows = {},{}
    for k in LAWS:
        with np.load(ROOT/(k+'.npz')) as bank:
            xy = bank['center'][:,1]
            z = bank['reading'][:,1].reshape(-1,9,9)
            p = paths(xy.reshape(-1,9,2,2))
            predictions = []
            for choice in model['ties']:
                a = selected(p,z,dict(bases=model['bases'],selected=choice))
                predictions.append(choose(p,a)[0])
            y = bank['truth'][:,1]
            keep = bank['keep'][:,1,0]
            out = np.stack(predictions,-1).reshape(*y.shape,-1)
            base = bank['answers'][:,1]
            np.testing.assert_array_equal(out[:,:,0],base[:,:,METHODS.index('shared_direction')])
            np.testing.assert_array_equal(out[:,:,0],base[:,:,METHODS.index('classical_direction')])
            aug = np.stack([out[:,:,model['fitted'][0]],vote(out,model['classic']),
                            vote(out,model['fitted'])],-1)
            all_rows[k] = np.concatenate([out,aug],-1)
            errors = ((all_rows[k]!=y[:,:,None])|(y[:,:,None]<0))
            results[k] = dict(release=errors[keep].sum((0,1)).tolist(),
                              all=errors.sum((0,1)).tolist())
    for group in ('TQ','RBUX','SJ'):
        results[group] = {split:np.array([results[k][split] for k in group]).sum(0).tolist()
                          for split in ('release','all')}
    npz(ROOT/'tied_answers.npz',**all_rows)
    save(ROOT/'tied_scores.json',dict(config=digest(f),scores=results))
    print('TQ first fitted, conventional vote, fitted vote',results['TQ']['release'][-3:])


if __name__=='__main__':
    main(sys.argv[1])
