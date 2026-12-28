"""Locked evaluation of four nested identity filters and five forced decoders."""
from hashlib import sha256
import json

import numpy as np
from b4511_forecast import prefix_tracks
from b4511_score import path_cost, swap, TAGS
from b4512_grid import BLOCKS, CASES, ERROR, LAWS, OBS, ROOT, SELECT, V, file
from b4512_lens import BITS, RULES, classify

CAPS = ['declared','prefix']
MISSING = 4
UNKNOWN = -1


def predict(x):
    """Five decoders with actual time units. B45.11's path_cost takes ticks at 15 Hz."""
    seq = np.logical_xor.reduce([swap(x[:,i],x[:,i+1]) for i in range(4)])
    dp = path_cost(x,OBS*15)[1].argmin(1)
    costs,chains = [],[]
    for j in (1,2,3):
        use = np.arange(5)!=j
        costs.append(path_cost(x[:,use],OBS[use]*15))
        chains.append(swap(x[:,0],x[:,j]) ^ swap(x[:,j],x[:,-1]))
    trim_speed,trim_dp = np.min(costs,axis=0).argmin(-1)
    vote = np.sum(chains,axis=0)>=2
    return np.stack([seq,dp,trim_speed,trim_dp,vote],axis=1).astype('i1')


def history_cap(prefix):
    valid = np.isfinite(prefix).all((1,2,3))
    v = np.full(len(prefix),np.nan)
    if valid.any():
        a = prefix_tracks(prefix[valid])
        v[valid] = np.linalg.norm(np.diff(a,axis=1),axis=-1).max((1,2))/.25
    return v


def infer(x,prefix):
    """Independent batch rows. No motion variables, fault indices, labels or masks."""
    valid = np.isfinite(x).all((1,2,3))
    cap = np.stack([np.full(len(x),V),history_cap(prefix)],axis=1)
    controls = np.full((len(x),len(TAGS)),UNKNOWN,'i1')
    if valid.any():
        controls[valid] = predict(x[valid])
    masks = np.full((len(x),len(CAPS),len(RULES)),MISSING,'u1')
    reasons = np.zeros((len(x),len(CAPS),24),'i1')
    weights = np.zeros((len(x),len(CAPS),24,2))
    for c in range(len(CAPS)):
        ok = valid & np.isfinite(cap[:,c])
        if ok.any():
            masks[ok,c],reasons[ok,c],weights[ok,c] = classify(
                x[ok],OBS,cap[ok,c],ERROR)
    forced = np.where((masks==1)|(masks==2),masks.astype('i1')-1,
                      controls[:,None,3:4])
    return dict(valid=valid,cap=cap,controls=controls,masks=masks,forced=forced,
                reasons=reasons,weights=weights)


def evaluate(x,actual,peak,outputs):
    """Identify every path supported by the actual motion at the nominal times."""
    delta = np.stack([x-actual,x-actual[:,:,::-1]],axis=2)
    costs = (delta**2).sum((3,4))
    anchors = costs[:,[0,4]]
    tied = (anchors[:,:,0]==anchors[:,:,1]).any(1)
    lost = ~np.isfinite(anchors).all((1,2))
    start,finish = anchors.argmin(2).T
    truth = (start^finish).astype('i1')
    truth[tied|lost] = UNKNOWN
    local = np.linalg.norm(delta,axis=-1).max(3)
    align = np.minimum(local[:,:,0],local[:,:,1])
    paths = []
    for omit in (1,2,3):
        idx = np.arange(5)!=omit
        chosen = start[:,None,None]^BITS[None]
        good = local[:,idx][np.arange(len(x))[:,None,None],np.arange(4),chosen]<=ERROR
        paths.append(good.all(-1)&(BITS[:,3]==truth[:,None]))
    paths = np.concatenate(paths,axis=1)
    speed_ok = outputs['cap']>=peak[:,None]
    premises = (outputs['valid'] & paths.any(1))[:,None] & speed_ok
    return dict(tied=tied,lost=lost,truth=truth,local_error=align,paths=paths,
                speed_ok=speed_ok,premises=premises)


def score(f):
    centers = f['restored']
    x = centers[:,SELECT].reshape(-1,5,2,2)
    prefix = np.repeat(centers[:,:5],len(CASES),axis=0)
    out = infer(x,prefix)
    peak = np.repeat(f['peak'],len(CASES),axis=0)
    actual = np.repeat(f['actual'][:,4:],len(CASES),axis=0)
    ref = evaluate(x,actual,peak,out)
    arrays = {k:z.reshape(len(centers),len(CASES),*z.shape[1:]) for k,z in {**out,**ref}.items()}
    return dict(seed=f['seed'],keep=f['keep'],**arrays)


def count(x):
    return int(np.sum(x))


def forced_stats(y,pred,ref):
    err = (pred!=y)|(y<0)
    base = (ref!=y)|(y<0)
    return dict(failures=count(err),by_case=err.sum(0).tolist(),
                any=count(err.any(1)),all=count(err.all(1)),no_output=count(pred<0),
                differs=count(pred!=ref),helped=count(base&~err),harmed=count(err&~base),
                net=count(base)-count(err),groups_helped=count(base.any(1)&~err.any(1)),
                groups_harmed=count(err.any(1)&~base.any(1)))


def decisions(z,y):
    single = (z==1)|(z==2)
    right = single & (z==y+1) & (y>=0)
    wrong = single & (z!=y+1) & (y>=0)
    dropped = (z!=MISSING) & (y>=0) & ((z & (1<<np.maximum(y,0)))==0)
    return right,wrong,dropped


def conditional(z,y,scope):
    good,wrong,cut = decisions(z,y)
    return dict(n=count(scope),correct=count(good&scope),wrong=count(wrong&scope),
                ambiguous=count((z==3)&scope),empty=count((z==0)&scope),
                missing=count((z==MISSING)&scope),unscorable_single=count(
                    ((z==1)|(z==2))&scope&(y<0)),true_eliminated=count(cut&scope),
                groups_wrong=count((wrong&scope).any(1)),
                groups_true_eliminated=count((cut&scope).any(1)),
                correct_by_case=(good&scope).sum(0).tolist(),
                wrong_by_case=(wrong&scope).sum(0).tolist())


def summary(a,case_ids):
    y = a['truth'][:,case_ids]
    ctrl = a['controls'][:,case_ids]
    ref = ctrl[:,:,3]
    valid = a['valid'][:,case_ids]
    path = a['paths'][:,case_ids]
    result = dict(groups=len(y),cases=[CASES[k] for k in case_ids],n=y.size,
                  missing=count(~valid),missing_anchor=count(a['lost'][:,case_ids]),
                  tied=count(a['tied'][:,case_ids]),localized=count(path.any(2)),
                  controls={k:forced_stats(y,ctrl[:,:,j],ref) for j,k in enumerate(TAGS)})
    for c,mode in enumerate(CAPS):
        masks = a['masks'][:,case_ids,c]
        forced = a['forced'][:,case_ids,c]
        speed = a['speed_ok'][:,case_ids,c]
        prem = a['premises'][:,case_ids,c]
        rejected = a['reasons'][:,case_ids,c]!=0
        ex = dict(speed_ok=count(speed),premises=count(prem),valid_paths=count(path&prem[:,:,None]),
                  lost_valid_paths=count(path&prem[:,:,None]&rejected),
                  no_cap=count(~np.isfinite(a['cap'][:,case_ids,c])),rules={},gain={})
        correct = []
        for k,rule in enumerate(RULES):
            z = masks[:,:,k]
            ex['rules'][rule] = dict(total=conditional(z,y,np.ones_like(prem)),
                                     qualified=conditional(z,y,prem),
                                     outside=conditional(z,y,~prem),
                                     forced=forced_stats(y,forced[:,:,k],ref))
            correct.append(decisions(z,y)[0])
        for k,name in enumerate(RULES[:-1]):
            gain = correct[-1]&~correct[k]&prem
            loss = correct[k]&~correct[-1]&prem
            ex['gain'][name] = dict(cases=count(gain),groups=count(gain.any(1)),
                                    lost=count(loss),by_case=gain.sum(0).tolist(),
                                    group_ids=a['seed'][gain.any(1)].tolist())
        result[mode] = ex
    return result


def summarize(a):
    cuts = dict(primary=[0,1,2,3],stale=[4,5,6],combined=list(range(7)))
    cuts.update({name:[i] for i,name in enumerate(CASES)})
    return {kind:{name:summary({k:x[idx] for k,x in a.items()},ids)
                  for name,ids in cuts.items()}
            for kind,idx in [('release',a['keep']),('all',slice(None))]}


def gates(studies):
    out = {}
    for rule in ('pairs','triples'):
        passed = {}
        for law in LAWS:
            d = studies[law]['release']['primary']['declared']
            gain = d['gain'][rule]
            q = d['rules']['joint']['qualified']
            passed[law] = (gain['groups']>0 and gain['lost']==0 and d['lost_valid_paths']==0
                           and q['wrong']==0 and q['true_eliminated']==0)
        out[rule] = dict(by_family=passed,passed=all(passed.values()))
    return out


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    studies = {}
    for law in LAWS:
        blocks = []
        for j in range(BLOCKS):
            with np.load(file(law,j)) as f:
                blocks.append(score(f))
        arrays = {k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
        np.savez_compressed(ROOT/f'{law}.npz',**arrays)
        studies[law] = summarize(arrays)
        print(law,studies[law]['release']['primary']['declared']['gain'],flush=True)
    save(ROOT/'results.json',dict(cases=CASES,caps=CAPS,rules=RULES,controls=TAGS,
                                  hypotheses=gates(studies),studies=studies))
