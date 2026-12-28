"""Post-test accounting of candidate coverage, selected actions, and high predicted advantage."""
from pathlib import Path
import json
import numpy as np

ROOT = Path('b44/axis')
SPLITS = dict(new=slice(0,96),repeat=slice(96,128),field=slice(0,24),spread=slice(24,48),
              fork=slice(48,72),relay=slice(72,96),harmonic=slice(120,128))


def audit(b,s):
    common,valid = b['common'][s],b['ok'][s]
    keep = common[:,:,None]&valid
    truth = np.broadcast_to(b['truth'][s][:,:,None],valid.shape)
    model,dp = b['axis'][s],b['anisodp'][s]
    index = (*np.indices(valid.shape),truth)
    available = b['offers'][s][index]
    old = b['offers16'][s][index]
    unique = keep&available&~old
    missing = keep&~available
    selectable = keep&available&(model!=truth)
    assert (dp[unique]==truth[unique]).all()
    assert (model[missing]!=truth[missing]).all()
    overrides = keep&(model!=dp)
    outcomes = b['outcomes'][s][(*np.indices(valid.shape),model.clip(min=0))]
    gain = outcomes[...,2]-outcomes[...,0]
    assert (gain[overrides]>0).all()
    def count(mask):
        return int(mask.sum())
    def changes(m):
        return dict(n=count(m),rescue=count(m&(model==truth)),harm=count(m&(dp==truth)),
                    predicted_net=float(gain[m].astype('d').sum()))
    by_gain = []
    for left,right in zip([0,.25,.5,.75,.9],[.25,.5,.75,.9,1.01]):
        by_gain.append(dict(left=left,right=right,**changes(overrides&(gain>=left)&(gain<right))))
    locked = keep&(b['offers'][s].sum(-1)==1)
    pers = common&valid.all(2)&(model!=truth).all(2)
    return dict(eligible=count(keep),absent=count(missing),available_but_wrong=count(selectable),
                dp_only_correct=count(unique),discarded=count(unique&(model!=truth)),
                unanimous_wrong=count(locked&(model!=truth)),
                uncovered_but_cubic_correct=count(missing&(b['cubic'][s]==truth)),
                four_errors=count(pers),all_four_with_correct_option=count(pers&available.all(2)),
                no_option_in_any_draw=count(pers&~available.any(2)),
                four_harms=count(pers&(dp==truth).all(2)),
                overrides=changes(overrides),by_gain=by_gain)


def main():
    with np.load(ROOT/'stable.npz',allow_pickle=False) as f:
        b = {k:f[k] for k in ['truth','common','ok','axis','anisodp','outcomes','offers','offers16','cubic']}
    summary = json.loads((ROOT/'results.json').read_text())
    report = {}
    for key,idx in SPLITS.items():
        x = audit(b,idx)
        reference = summary[key]['metrics']
        assert x['absent']+x['available_but_wrong']==reference['axis']['errors']-summary[key]['missing']
        assert x['overrides']['harm']==reference['anisodp']['harm']
        assert x['overrides']['rescue']==reference['anisodp']['rescue']
        assert sum(r['n'] for r in x['by_gain'])==x['overrides']['n']
        report[key] = x
        print(key,x['absent'],x['available_but_wrong'],x['four_harms'],x['by_gain'][-1])
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
