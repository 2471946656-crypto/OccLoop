"""Post-test intervention. Scale the trained local residual with every other quantity fixed."""
import json
import torch
import numpy as np
from b44_evidence import singles
from b442_path import combine,encode
from b442_cal import restore
from b442_bank import TEST,RECHECK,NEW,FAMILIES,OUT,scenario,file
from b44 import interval

LEVELS = [0.,.1,.25,.5,.75,1.]


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    net,_ = restore('joint')
    pred = []
    for j in [*TEST,*RECHECK]:
        with np.load(file(j)) as f:
            x,p = encode(singles(f['restored']))
        r = net.body(x)
        pred.append(np.stack([combine(p+t*r).argmax(1).numpy().reshape(80,4) for t in LEVELS]))
    return np.stack(pred,1)


def main():
    pred = run()
    with np.load(OUT/'policy.npz') as f:
        truth,ok,common,old = (f[k] for k in ['truth','ok','common','joint_solo'])
    pred = np.where(ok[None],pred,-1).astype('i1')
    np.testing.assert_array_equal(pred[-1],old)
    np.savez_compressed(OUT/'residual.npz',prediction=pred,levels=LEVELS)
    parts = dict(unseen=TEST,repeat=RECHECK)
    parts.update({k:[j for j in [*TEST,*RECHECK] if scenario(j)==k] for k in NEW+FAMILIES})
    result = {}
    for k,idx in parts.items():
        wrong = ((pred[:,idx]!=truth[idx][None,:,:,None])&common[idx][None,:,:,None])
        diff = wrong[0].astype(int)-wrong[-1]
        result[k] = dict(levels=LEVELS,errors=wrong.sum((1,2,3)).tolist(),
                         rescue=int((diff>0).sum()),harm=int((diff<0).sum()),
                         saved=interval(diff.sum((1,2)),4 if k in ('unseen','repeat') else 1))
        print(k,result[k]['errors'],flush=True)
    (OUT/'residual.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
