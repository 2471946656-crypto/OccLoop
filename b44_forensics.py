"""Historical B43.2 audit only. The additional-coverage counts are offline upper bounds."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path('b44')
HIST = Path('b43')


def audit():
    with np.load(HIST/'follow_policy.npz') as f:
        fields = {k:f[k] for k in f.files}
    names = json.loads((HIST/'router.json').read_text())['experts']
    ok = fields['common'][:,:,None]
    y = fields['truth'][:,:,None]
    current = (fields['router']!=y)&ok
    fail = {k:(fields[k]!=y)&ok for k in [*names,'dp','fitted']}
    all8 = np.stack([fail[k] for k in names]).all(0)
    all10 = all8&fail['dp']&fail['fitted']
    results = {}
    for k,sl in [('all',slice(None)),('cycloid',slice(12)),('slow',slice(12,24)),('mix',slice(24,None))]:
        n = current[sl]
        orig = all8[sl]
        more = all10[sl]
        answer = dict(trials=int(ok[sl].sum()*4),errors=int(n.sum()),old_oracle=int(orig.sum()),
                      new_oracle=int(more.sum()),coverage=int((orig&~more).sum()),
                      recurring_orig=int(orig.all(2).sum()),recurring_more=int(more.all(2).sum()))
        for method in ('dp','fitted'):
            d = fail[method][sl]
            answer[method] = dict(errors=int(d.sum()),rescued=int((n&~d).sum()),
                                  harmed=int((d&~n).sum()),new_correct=int((orig&~d).sum()))
        results[k] = answer
    with (ROOT/'historical.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('run seed repeat truth old_choice raw_dp fitted_dp all8_wrong all10_wrong'.split())
        for j,i,r in zip(*np.where(np.broadcast_to(ok,current.shape))):
            writer.writerow([88+j,fields['seed'][j,i],r,y[j,i,0],fields['router'][j,i,r],
                             fields['dp'][j,i,r],fields['fitted'][j,i,r],int(all8[j,i,r]),int(all10[j,i,r])])
    (ROOT/'historical.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)


if __name__=='__main__':
    audit()
