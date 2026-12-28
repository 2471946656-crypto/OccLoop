"""Descriptive post-score diagnostic. Fault labels never enter the primary decoders."""
import json
import numpy as np
from b4512_grid import CASES, LAWS, ROOT


def summarize(selected,possible,errors):
    d = dict(cases=int(selected.size),uncertain=int(selected.sum()),
             uncertain_known_location=int(possible.sum()),dp_errors=int(errors.sum()),
             dp_errors_still_uncertain=int((errors&possible).sum()),
             dp_errors_excluded=int((errors&~possible).sum()))
    return d


def audit():
    tables = {}
    for law in LAWS:
        with np.load(ROOT/f'{law}.npz') as data:
            keep = data['keep']
            # Use frozen 24-path masks and the declared cap. Exclude clean rows.
            reasons = data['reasons'][keep,1:,0]
            initial = data['masks'][keep,1:,0,3]==3
            truth = data['truth'][keep,1:]
            err = data['controls'][keep,1:,3]!=truth
        # All and only the eight assignments omitting the replaced observation.
        survive = (reasons==0).reshape(len(initial),6,3,4,2).any(3)
        known = survive[:,np.arange(6),np.arange(6)%3]
        assert np.array_equal(known[:,:3],known[:,3:])
        assert np.take_along_axis(known,truth[:,:,None],axis=2).all()
        ambiguous = known.all(2)
        assert np.all(~ambiguous|initial)
        assert np.all(~err|initial)
        tables[law] = {}
        for key,use in [('angle',slice(3)),('stale',slice(3,6)),('both',slice(None)),
                        *[(s,k) for k,s in enumerate(CASES[1:])]]:
            tables[law][key] = summarize(initial[:,use],ambiguous[:,use],err[:,use])
    return tables


if __name__=='__main__':
    out = audit()
    for law,t in out.items():
        print(law,t['both'])
    (ROOT/'fault_location.json').write_text(json.dumps(out,indent=2)+'\n',
                                             encoding='utf-8',newline='\n')
