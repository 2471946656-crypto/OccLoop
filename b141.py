"""New sequences, with preference returning after nine groups."""
from b14 import *


def audit(start,w):
    z,log = observe(start,'rnn')
    rows,samples = trace(z,w,3)
    pay = np.stack([p for x,p in samples],1)[1::2]
    acts = rows[1::2,:-3,1].astype(int)
    chosen = np.take_along_axis(pay,acts[...,None],2)[...,0]
    advantage = chosen-pay[:,:,1]
    # Future observations scored after replay, never used to choose an action.
    report = dict(better=int((advantage>0).sum()),worse=int((advantage<0).sum()),
                  mean_gain=float(advantage.mean()),oracle_gap=float((pay.max(2)-chosen).mean()))
    with np.load(ROOT/f'{start}.npz') as f:
        y = (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,40)
    with np.load(ROOT/f'order{start}.npz') as f:
        mode,switch = f['mode'],f['switch']
    for key,ban in [('full',None),('no_clear',2),('no_hold',0)]:
        pred = trace(z,w,ban=ban)[0][1::2,:,0]
        err = (pred!=y)&log['release'][1::2]
        report[key] = int(err[mode!=0].sum())
    print(start,report)
    return report


if __name__=='__main__':
    weights = {f'cf{h}':train(h) for h in [1,3,6]}
    evaluate(134000,weights,'cf3')
    result = {s:audit(s,weights['cf3']) for s in [130000,134000]}
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
