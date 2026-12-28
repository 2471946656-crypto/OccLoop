"""Conditional selected-frame checks on the public B45.2 image bank."""
import json
import numpy as np

from b452_grid import SCENES, LAWS, V, TIMES, P, file
from b455_fault import check
from b455_audit import ROOT, BUDGET

STAMP = TIMES[[4,10,11,5]]


def counts(status,answers,y,eligible):
    ok = status=='unique'
    wrong = ok & (answers!=y).any(1)
    assert not (wrong & eligible).any()
    return dict(total=len(status), unique=int(ok.sum()), wrong=int(wrong.sum()),
                ambiguous=int((status=='ambiguous').sum()), infeasible=int((status=='infeasible').sum()),
                invalid=int((status=='missing').sum()), premise=int(eligible.sum()),
                unique_premise=int((ok&eligible).sum()), wrong_premise=int((wrong&eligible).sum()))


def scene(z,x,y,side,error):
    # x is the trajectory in true label order, used only to check assumptions after decoding.
    valid = np.isfinite(z).all((2,3))
    d = np.linalg.norm(z[:,:,None]-x[:,:,P],axis=-1)
    residual = d.max(3).min(2)
    # At the endpoints require the specific slot order of the archived reference.
    for k in (0,3):
        nearest = np.square(d[:,k]).sum(2).argmin(1)
        residual[:,k] = d[np.arange(len(z)),k,nearest].max(1)
    assert (np.linalg.norm(np.diff(x,axis=1),axis=-1)/np.diff(STAMP)[None,:,None] <= V+1.e-10).all()
    good = residual<=error+1.e-10
    row = np.arange(len(z))
    ends = good[:,0] & good[:,3]
    eligible = dict(plain=good.all(1), tolerant=ends & good[:,1:3].any(1),
                    flagged=ends & good[row,2-side])
    result = {}
    for name in eligible:
        status = np.full(len(z),'missing',dtype='U12')
        answers = np.full(y.shape,-1)
        for i in row:
            ids = [0,2-int(side[i]),3] if name=='flagged' else [0,1,2,3]
            if not valid[i,ids].all():
                continue
            decoded = check(z[i,ids],STAMP[ids],V,int(name=='tolerant'),error)
            status[i] = decoded['status']
            if status[i]=='unique':
                answers[i] = decoded['exit_to_entry']
        if name=='plain':
            initial_mask = status=='unique'
            initial_wrong = initial_mask & (answers!=y).any(1)
        result[name] = counts(status,answers,y,eligible[name])
        if name=='tolerant':
            ok = status=='unique'
            assert not ((initial_mask & ok) & (initial_wrong != (answers!=y).any(1))).any()
            result[name].update(plain_wrong_to_abstain=int((initial_wrong & ~ok).sum()),
                                recovered=int((~initial_mask & ok & (answers==y).all(1)).sum()),
                                new_wrong=int((~initial_mask & ok & (answers!=y).any(1)).sum()))
    return result


def run(law):
    prev = json.loads((BUDGET/'sensor.json').read_text())[law]
    blocks = []
    for j in range(20):
        with np.load(file(law,j)) as f:
            mask = f['keep']
            blocks.append((f['restored'][mask],f['actual'][mask],P[f['truth'][mask]],f['side'][mask]))
    obs,x,y,side = map(np.concatenate,zip(*blocks))
    x = np.repeat(x[:,[4,10,11,5]],2,axis=0)
    y,side = [np.repeat(a,2,axis=0) for a in (y,side)]
    out = {}
    for j,key in enumerate(SCENES):
        cols = [4,10+4*j,11+4*j,5,4,12+4*j,13+4*j,5]
        z = obs[:,cols].reshape(-1,4,3,2)
        out[key] = {}
        for error in (0.,.030):
            rs = scene(z,x,y,side,error)
            ref = prev[key][str(error)]
            assert rs['plain']['unique']==ref['unique']
            assert rs['plain']['wrong']==ref['unique_wrong']
            assert rs['plain']['infeasible']==ref['infeasible']
            assert rs['plain']['premise']==ref['premise_met']
            out[key][str(error)] = rs
        print(law,key,flush=True)
    return out


if __name__=='__main__':
    out = {k:run(k) for k in LAWS}
    (ROOT/'sensor.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf8')
