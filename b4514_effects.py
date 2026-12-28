"""Descriptive paired analysis after the primary scores, no fitting or selection."""
import json
import numpy as np
from b4514_grid import ROOT, LAWS, save, digest
from b4514_score import paired
from b4514_verify import exact_tail

COMPARISONS = [
    ('meter_in_dp','classical_direction','fitted_dp'),
    ('rank_given_meter','fitted_dp','learned'),
    ('classic_vote_vs_model','classic_vote','learned'),
    ('fitted_vote_vs_model','fitted_vote','learned'),
    ('preserve_skipped_direction','skip_meter','learned')]


def main():
    meta = json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
    tie = json.loads((ROOT/'ties.json').read_text(encoding='utf-8'))
    x = tie['ties'][0]
    y = tie['ties'][tie['fitted'][0]]
    assert x[1]==1 and y[1]==8 and x[:1]+x[2:]==y[:1]+y[2:]
    held = {}
    cases = {}
    for law in LAWS:
        with np.load(ROOT/(law+'.npz')) as d, np.load(ROOT/'tied_answers.npz') as t:
            idx = d['keep'][:,1,0]
            truth = d['truth'][:,1]
            errors = {name:d['answers'][:,1,:,j]!=truth for j,name in enumerate(meta['methods'])}
            for j,key in enumerate(('fitted_dp','classic_vote','fitted_vote')):
                errors[key] = t[law][:,:,-3+j]!=truth
            for j,key in enumerate(('flat','ramp','offset')):
                errors[key] = d['answers'][:,j,:,meta['methods'].index('learned')]!=d['truth'][:,j]
            held[law] = {k:v[idx] for k,v in errors.items()}
            cases[law] = {k:dict(total=int(v.sum()),release=int(v[idx].sum()),
                                 per_carrier=np.bincount(v[idx].sum(1),minlength=1+v.shape[1]).tolist())
                          for k,v in errors.items()}
    by_group = {}
    for i,group in enumerate(('TQ','T','Q','RBUX','SJ','L')):
        table = {}
        def data(k):
            return np.stack([held[s][k] for s in group])
        for j,(name,b,a) in enumerate(COMPARISONS):
            baseline,proposal = data(b),data(a)
            stats = paired(baseline,proposal,2000+i*10+j)
            total = (baseline.astype(int)-proposal.astype(int)).sum(-1)
            assert exact_tail(total)==(stats['tail'],stats['p'])
            for key in ('passed','below_one_percent'):
                del stats[key]
            stats['base_errors'] = stats.pop('reference')
            stats['proposal_errors'] = stats.pop('learned')
            table[name] = dict(base=b,proposal=a,**stats)
        by_group[group] = table
    save(ROOT/'effects.json',dict(design='Post-test descriptive contrasts, no selection or new gate',
                                  input=digest(ROOT/'results.json'),tie_data=digest(ROOT/'tied_answers.npz'),
                                  by_law=cases,paired=by_group))
    for k,r in by_group['TQ'].items():
        print(k,r['base_errors'],r['proposal_errors'],r['helped'],r['harmed'],r['ci_points'],r['p'])


if __name__=='__main__':
    main()
