"""Save a flash on high-confidence probes only. Never borrow future budget."""
import json
import numpy as np
from b22_eval import ROOT,SEEDS,B,paths,posterior,anchors,run

TESTS = (245000,246000,247000)


def banked(conf,policy):
    high,lo,hi,cap = policy
    count = np.ones(len(conf),int)
    forced = np.zeros(len(conf),int)
    for i in range(len(conf)):
        if i%B==0:
            credit = 0
        remaining = B-1-i%B
        if credit<min(cap,remaining) and conf[i,0]>=high:
            count[i] = 0
            credit += 1
        elif credit and (credit>remaining or lo<=conf[i,1]<hi):
            count[i] = 2
            forced[i] = int(credit>remaining)
            credit -= 1
        if remaining==0:
            assert credit==0
    return count,forced


def configure():
    cfg = json.loads((ROOT/'config.json').read_text())
    cfg['policy'] = [.98,.45,.95,2]
    d = paths(241000)
    for seed in SEEDS:
        c = posterior(d,seed).max(2)
        k,_ = banked(c,cfg['policy'])
        cfg[str(seed)]['dynamic'] = anchors(c[np.arange(len(k)),k])
        print(seed,np.bincount(k,minlength=3),flush=True)
    (ROOT/'bankconfig.json').write_text(json.dumps(cfg,indent=2)+'\n')


if __name__=='__main__':
    configure()
    for s in TESTS:
        run(s,banked,'bank')
