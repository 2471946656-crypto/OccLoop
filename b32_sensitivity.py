"""Exploratory observation dropout and conservative localization envelopes."""
import json
import numpy as np
from b32_bank import ROOT,TEST
from b32_reach import read,filter_paths,schedule


def summarize(s):
    o,x = read(s)
    y = np.load(ROOT/f'tracks{s}.npz')['label']
    def score(ticks,scale=1.):
        f = filter_paths(o,x,np.tile(ticks,(len(y),1)),scale=scale)
        return dict(unique=float((f[:,-1].sum(1)==1).mean()),
                    excluded=int((~f[np.arange(len(y)),:,y]).any(1).sum()))
    return dict(missing=[score(np.delete(np.arange(9),j)) for j in range(9)],
                envelope={str(c):score(np.arange(9),c) for c in (1.,1.25,1.5,2.)})


if __name__=='__main__':
    out = {s:summarize(s) for s in TEST}
    (ROOT/'sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
    for s,v in out.items():
        print(s,np.round([m['unique'] for m in v['missing']],4),v['envelope'])
