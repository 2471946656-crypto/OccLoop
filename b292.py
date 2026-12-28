"""Frozen independent follow-up. Three heads share calibration, not trainable weights."""
import json
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from b29_bank import ROOT,CAL,build
from b29_model import observations,SEEDS,effect
from b29_eval import scheduled,fit,run,summarize
from b29_audit import audit

FOLLOW = (313000,314000,315000)


def pooled():
    cfg = json.loads((ROOT/'calibration.json').read_text())
    rows = []
    for s in CAL:
        d,out = observations(s)
        n = (out.argmax(-1)==d['y'][:,None]).sum(0).numpy()
        for seed in SEEDS:
            a,b,p,slots,_ = scheduled(d,seed,29,cfg[str(seed)])
            rows.append((p[slots],effect(n,a,b)[slots]))
    x,y = (np.concatenate(v) for v in zip(*rows))
    assert len(x)==540
    cfg['shared'] = fit(x,y,scale=3).tolist()
    (ROOT/'shared.json').write_text(json.dumps(cfg['shared'],indent=2)+'\n')
    return cfg


def evaluate():
    cfg = pooled()
    summarize([run(s,cfg) for s in FOLLOW],method='shared',name='follow.json')
    report = audit(FOLLOW,('shared',))
    (ROOT/'follow_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for k in ('auto','shared'):
        print(k,[report[k]['forecast'][str(seed)]['actions'] for seed in SEEDS],report[k]['counts'])


if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(build,FOLLOW,(237000,238000,239000),[Path(sys.argv[1])]*3))
    evaluate()
