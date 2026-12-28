"""Separate two-slot geometry, ranking and exhaustive path checks. No refit."""
from itertools import product
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from hashlib import sha256
import argparse
import json
import numpy as np

from b4511_score import evaluate
from b4511_forecast import PATH,ROOT,SHA

TAU = np.pi/4*(1-64*np.finfo(float).eps)
TIMES = np.array([0,3,4,5,8])


def bounds(q):
    """Per-step speed and spacing from vector areas, not closest-time clipping."""
    rel = q[:,:,0]-q[:,:,1]
    a,b = rel[:,:-1],rel[:,1:]
    v = b-a
    area = np.abs(a[...,0]*b[...,1]-a[...,1]*b[...,0])
    is_inside = ((a*v).sum(-1)<0)&((b*v).sum(-1)>0)
    norms = np.hypot(rel[...,0],rel[...,1])
    d = np.minimum(norms[:,:-1],norms[:,1:])
    d[is_inside] = area[is_inside]/np.hypot(v[...,0],v[...,1])[is_inside]
    disp = q[:,1:]-q[:,:-1]
    spd = np.hypot(disp[...,0],disp[...,1]).max(2)
    return spd,d


def reference(dense):
    v,d = bounds(dense)
    def good(a,b):
        return (b-a)*v[:,a:b].max(1)<TAU*d[:,a:b].min(1)
    return np.stack([good(0,3),good(3,8),good(0,4),good(4,8),good(0,5),good(5,8)]).all(0), (
           5*v.max(1)<TAU*d.min(1))


def sorted_pair(x,rng):
    tie = rng.random(x.shape[:-1])
    a,b = x[:,:,0],x[:,:,1]
    flip = ((a[:,:,0]>b[:,:,0])|((a[:,:,0]==b[:,:,0])&
         ((a[:,:,1]>b[:,:,1])|((a[:,:,1]==b[:,:,1])&(tie[:,:,0]>tie[:,:,1])))))
    out = x.copy()
    out[flip]=x[flip,::-1]
    return out,flip


def between(p,q):
    same = np.sum((p-q)**2,axis=(1,2))
    swap = np.sum((p-q[:,::-1])**2,axis=(1,2))
    return swap<same


def independent_prefix(prefix,model):
    chain = prefix.copy()
    flipped = np.zeros(len(chain),bool)
    for col in range(1,5):
        flipped ^= between(prefix[:,col-1],prefix[:,col])
        chain[flipped,col] = prefix[flipped,col,::-1]
    speed,space = bounds(chain)
    v,d = speed.max(1),space.min(1)
    enter = np.linalg.norm(chain[:,-1,0]-chain[:,-1,1],axis=-1)
    first = np.linalg.norm(chain[:,0,0]-chain[:,0,1],axis=-1)
    mean = (chain[:,-1]-chain[:,0])*.25
    drift = np.linalg.norm(mean,axis=-1).max(1)
    future = np.stack([chain[:,-1],chain[:,-1]+8*mean],axis=1)
    projected = bounds(future)[1][:,0]
    accel = np.linalg.norm(np.diff(np.diff(chain,axis=1),axis=1),axis=-1).max((1,2))
    def L(q):
        return np.log(np.maximum(q,1.e-4))
    k = np.log(np.pi/20)
    mat = np.array([k+L(d)-L(v),k+L(enter)-L(speed[:,-1]),k+L(projected)-L(v),
                    k+L(enter)-L(drift),L(enter)-L(first),L(v),L(enter),L(accel),L(d)-L(enter)]).T
    a = (mat-model['mean'])/model['std']
    z = model['beta'][0]+(a*np.asarray(model['beta'][1:])).sum(1)
    return 5*v<TAU*d,mat[:,model['selected']],1/(1+np.exp(-np.clip(z,-45,45)))


def independent_auc(y,s):
    _,inv,freq = np.unique(s,return_counts=True,return_inverse=True)
    ranks = (np.cumsum(freq)-(freq-1)/2)[inv]
    m = int(y.sum())
    if not m or m==len(y):
        return None
    return (ranks[y].sum()-m*(m+1)/2)/(m*(len(y)-m))


def exhaust(camera,idx):
    dt = np.diff(TIMES[idx])/15.
    cost = np.full((len(camera),2,2),np.inf)
    for path in product((0,1),repeat=len(idx)-1):
        labels = np.array([(1,0) if turn else (0,1) for turn in (0,)+path])
        seq = camera[:,idx[:,None],labels,:]
        vel = (seq[:,1:]-seq[:,:-1])/dt[None,:,None,None]
        speed = (np.square(vel).sum((2,3))*dt).sum(1)
        acc = (np.square(vel[:,1:]-vel[:,:-1]).sum((2,3))/(dt[1:]+dt[:-1])).sum(1)
        pair = np.column_stack([speed,speed+.08*acc])
        cost[:,:,path[-1]] = np.minimum(cost[:,:,path[-1]],pair)
    return cost


def check_decisions(obs,truth,actual):
    candidates = np.zeros((len(obs),4,5),bool)
    ties = np.zeros(5,int)
    for t in range(4):
        view = obs.copy()
        if t:
            view[:,t] = obs[:,t-1]
        full = exhaust(view,np.arange(5))
        best = np.min([exhaust(view,np.delete(np.arange(5),j)) for j in (1,2,3)],axis=0)
        # Agreement of two independent binary paths is equivalent to majority.
        swaps = [between(view[:,0],view[:,k])^between(view[:,k],view[:,-1]) for k in (1,2,3)]
        confirm = ((swaps[0]&swaps[1])|(swaps[0]&swaps[2])|(swaps[1]&swaps[2]))
        serial = sum(between(view[:,i],view[:,i+1]).astype(int) for i in range(4))%2
        responses = np.column_stack([serial,full[:,1].argmin(1),best.argmin(2),confirm]).astype(bool)
        candidates[:,t] = responses^truth[:,None]
        for method,z in [(1,full[:,1]),(2,best[:,0]),(3,best[:,1])]:
            dif = candidates[:,t,method]!=actual[:,t,method]
            if dif.any():
                np.testing.assert_allclose(z[dif,0],z[dif,1],rtol=1.e-12,atol=1.e-14)
                ties[method]+=int(dif.sum())
    np.testing.assert_array_equal(candidates[:,:,[0,4]],actual[:,:,[0,4]])
    return ties


def audit(archive):
    report = json.loads((ROOT/'results.json').read_text(encoding='utf8'))
    model = json.loads((ROOT/'model.json').read_text(encoding='utf8'))
    assert model['archive_hash']==SHA
    assert sha256(archive.read_bytes()).hexdigest()==SHA
    assert sha256((ROOT/'model.json').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==report['model_sha256']
    assert sha256((ROOT/'masks.npz').read_bytes()).hexdigest()==report['masks_sha256']
    masks = np.load(ROOT/'masks.npz',allow_pickle=False)['n2']
    maxdev = np.zeros(2)
    aucdev = np.zeros(2)
    ties = np.zeros(5,int)
    n = 0
    with ZipFile(archive) as z:
        members = sorted(p for p in z.namelist() if p.startswith('data/2AB/') and p.endswith('.txt'))
        assert len(members)==10
        for j,filename in enumerate(members):
            raw = np.loadtxt(BytesIO(z.read(filename)),usecols=[1,2,4,5])
            x = raw[:54000].reshape(3600,15,2,2)
            n += len(x)
            original = evaluate(x,j,model)
            y,w = reference(x[:,4:13])
            np.testing.assert_array_equal(y,original['qualified'])
            np.testing.assert_array_equal(w,original['whole'])
            pre,entry = sorted_pair(x[:,:5],np.random.default_rng([451102,2,j]))
            post,exit_ = sorted_pair(x[:,[7,8,9,12]],np.random.default_rng([451103,2,j]))
            truth = np.logical_xor(entry[:,-1],exit_[:,-1])
            obs = np.concatenate([pre[:,4:5],post],axis=1)
            raw_flag,g,p = independent_prefix(pre,model)
            np.testing.assert_array_equal(raw_flag,original['flag_past'])
            for k,key in enumerate(['geometry','logistic']):
                maxdev[k] = max(maxdev[k],np.max(abs(original[key]-[g,p][k])))
                np.testing.assert_allclose(original[key],[g,p][k],atol=1.e-11,rtol=1.e-11)
            ties += check_decisions(obs,truth,original['errors'])
            for name,keep in [('released',masks[j]),('all',np.ones(len(y),bool))]:
                row = report[name]['recordings'][j]
                assert row['qualified']==int(y[keep].sum()) and row['whole']==int(w[keep].sum())
                assert row['flags']['past']['false_flags']==int((raw_flag&~y&keep).sum())
                for k,key in enumerate(['geometry','logistic']):
                    score = [g,p][k]
                    check = independent_auc(y[keep],score[keep])
                    baseline = row['auc'][key]
                    if check is not None:
                        aucdev[k] = max(aucdev[k],abs(check-baseline))
                        np.testing.assert_allclose(independent_auc(y[keep],original[key][keep]),baseline,atol=1.e-15)
                    else:
                        assert baseline is None
                for m,tag in enumerate(['sequential','dp','trim_speed','trim_dp','vote']):
                    arr = original['errors'][keep,:,m]
                    assert arr.sum(0).tolist()==row['identity']['all'][tag]['by_case']
                    assert int(arr.any(1).sum())==row['identity']['all'][tag]['any']
    return dict(recordings=10,windows=n,reference_intervals=6*n,
                shots_per_window=3,decisions_per_method=4*n,
                paths_per_case=16+3*8,total_enumerated=4*n*40,
                floating_tied_prediction_differences=ties.tolist(),max_score_difference=maxdev.tolist(),
                auc_difference_on_recomputed_floats=aucdev.tolist())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=PATH)
    record = audit(p.parse_args().archive)
    (ROOT/'recheck.json').write_bytes((json.dumps(record,indent=1,allow_nan=False)+'\n').encode())
    print(record)
