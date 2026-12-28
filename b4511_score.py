"""One locked follow-up on anonymous pairs. No training or calibration here."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import numpy as np
from b45_external import anonymize
from b4511_forecast import (PATH, ROOT, SLOTS, URL, SHA, masks, blocks, prefix_and_reference,
                           auc, plans, flag_stats, save, digest)

ORDERS = np.array([[0,1],[1,0]])
TAGS = ['sequential','dp','trim_speed','trim_dp','vote']
CASES = ['clean','stale_first','stale_middle','stale_last']


def path_cost(obs,times):
    """Minimum costs on both exit permutations, keeping last two states."""
    dt = np.diff(times)/15.
    rows = obs[:,:,ORDERS]
    start = rows[:,0,:1]
    previous = None
    for j,step in enumerate(dt):
        end = rows[:,j+1]
        vel = (end[:,None]-start[:,:,None])/step
        local = np.sum(vel**2,axis=(3,4))*step
        if previous is None:
            speed = smooth = local
        else:
            change = np.sum((vel[:,None]-previous[:,:,:,None])**2,axis=(-1,-2))
            speed = local+speed.min(1)[:,:,None]
            smooth = local+(smooth[:,:,:,None]+.08*change/(dt[j-1]+step)).min(1)
        previous = vel
        start = end
    return speed.min(1),smooth.min(1)


def swap(x,y):
    a = ((x-y)**2).sum((1,2))
    b = ((x-y[:,::-1])**2).sum((1,2))
    return b<a


def predict(obs):
    """One entrance, three internal sets, one exit. All five methods forced."""
    if obs.shape[1:]!=(5,2,2) or not np.isfinite(obs).all():
        raise ValueError('Need an anonymous pair at exactly five times')
    seq = np.logical_xor.reduce([swap(obs[:,i],obs[:,i+1]) for i in range(4)])
    ordinary = path_cost(obs,SLOTS)[1].argmin(1)
    trim = []
    chains = []
    for j in (1,2,3):
        keep = np.arange(5)!=j
        trim.append(path_cost(obs[:,keep],SLOTS[keep]))
        chains.append(swap(obs[:,0],obs[:,j]) ^ swap(obs[:,j],obs[:,-1]))
    tvel,tdp = np.min(trim,axis=0).argmin(-1)
    vote = np.sum(chains,axis=0)>=2
    return np.array([seq,ordinary,tvel,tdp,vote],dtype=bool).T


def observations(dense,j):
    """Use the same entrance as the fifth prefix set including randomized ties."""
    _,entry_index = anonymize(dense[:,:5],np.random.default_rng([451102,2,j]))
    remainder,ids = anonymize(dense[:,4+SLOTS[1:]],np.random.default_rng([451103,2,j]))
    first = entry_index[:,-1]
    entry = np.take_along_axis(dense[:,4],first[...,None],axis=1)
    obs = np.concatenate([entry[:,None],remainder],axis=1)
    truth = first[:,0]!=ids[:,-1,0]
    return obs,truth


def evaluate(dense,j,model):
    target = prefix_and_reference(dense,j)
    scores,flags = plans(target['x'],target['past'],model)
    obs,truth = observations(dense,j)
    errors = []
    for slot in range(4):
        camera = obs.copy()
        if slot:
            camera[:,slot] = camera[:,slot-1]
        errors.append(predict(camera)!=truth[:,None])
    tie = (obs[:,:,0]==obs[:,:,1]).all(2)
    return dict(whole=target['whole'],qualified=target['qualified'],
                duplicates=tie.any(1),boundary_ties=tie[:,[0,4]].any(1),
                errors=np.stack(errors,axis=1),**scores,
                **{'flag_'+k:v for k,v in flags.items()})


def identity_summary(errors):
    out = {}
    for k,tag in enumerate(TAGS):
        z = errors[:,:,k]
        out[tag] = dict(by_case=z.sum(0).tolist(),any=int(z.any(1).sum()),
                        all=int(z.all(1).sum()))
    dp,vote = errors[:,:,3].any(1),errors[:,:,4].any(1)
    out['vote_vs_trim_dp'] = dict(only_vote_failed=int((vote&~dp).sum()),
                                  only_dp_failed=int((dp&~vote).sum()))
    return out


def summary(a):
    y,err = a['qualified'],a['errors']
    rank = {tag:auc(y,a[tag]) for tag in ['geometry','logistic']}
    flags = {tag:flag_stats(y,v) for tag,v in a.items() if tag.startswith('flag_')}
    flags = {k[5:]:v for k,v in flags.items()}
    identity = {'all':identity_summary(err),'qualified':identity_summary(err[y])}
    for tag in flags:
        flag = a['flag_'+tag]
        if flag.any():
            identity[tag] = identity_summary(err[flag])
            identity[tag+'_false'] = identity_summary(err[flag&~y])
    return dict(windows=len(y),qualified=int(y.sum()),whole=int(a['whole'].sum()),
                recovered_by_local=int((y&~a['whole']).sum()),duplicates=int(a['duplicates'].sum()),
                boundary_ties=int(a['boundary_ties'].sum()),auc=rank,flags=flags,
                identity=identity)


def inference(trials):
    result = {}
    for tag in ['past','geometry','logistic']:
        result[tag+'_all_ten_met'] = all(t['flags'][tag]['meets_target'] for t in trials)
    if any(None in t['auc'].values() for t in trials):
        return dict(result,rank_comparison=None)
    log,geo = [np.array([z['auc'][tag] for z in trials]) for tag in ('logistic','geometry')]
    d = log-geo
    signs = np.array(list(product([-1,1],repeat=len(d))))
    p = float((np.abs(signs@d)>=abs(d.sum())-1e-13).mean())
    index = np.random.default_rng(451104).integers(0,len(d),(20000,len(d)))
    ci = np.percentile(d[index].mean(1),[2.5,97.5])
    result['rank_comparison'] = dict(mean_auc_logistic=float(log.mean()),
        mean_auc_geometry=float(geo.mean()),mean_difference=float(d.mean()),
        positive_trials=int((d>0).sum()),paired_recording_interval=ci.tolist(),
        sign_flip_p=p,passed=bool(p<.05 and d.mean()>0))
    return result


def score(path):
    model = json.loads((ROOT/'model.json').read_text(encoding='utf8'))
    assert model['archive_hash']==SHA
    with np.load(ROOT/'masks.npz',allow_pickle=False) as f:
        keep = f['n2']
        np.testing.assert_array_equal(keep,masks(2))
    reports = dict(source=URL,archive=SHA,model_sha256=sha256((ROOT/'model.json').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                   masks_sha256=digest(ROOT/'masks.npz'),order=CASES,frames=SLOTS.tolist())
    entries = [evaluate(dense,j,model) for j,dense in blocks(path,2)]
    for name,k in [('released',keep),('all',np.ones_like(keep))]:
        rows = [{field:value[mask] for field,value in entry.items()} for entry,mask in zip(entries,k)]
        trials = [summary(row) for row in rows]
        pooled = summary({key:np.concatenate([row[key] for row in rows]) for key in rows[0]})
        reports[name] = dict(pooled=pooled,recordings=trials,comparison=inference(trials))
    return reports


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,default=PATH)
    data = score(ap.parse_args().archive)
    save(data,ROOT/'results.json')
    print(json.dumps(data['released']['comparison']))
    print(json.dumps(data['released']['pooled']))
    if data['all']['pooled']['identity']['qualified']['vote']['any']:
        raise RuntimeError('Reference disagreement inside six bounds. Preserve and investigate.')
