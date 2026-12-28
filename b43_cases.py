"""B43 retrospective diagnostic. Simulator coordinates never enter a prospective policy."""
from pathlib import Path
import csv
import json
import numpy as np
import torch
from b423_bank import IDS, trajectory, P
from b422 import dp
from b422_fit import bank, logits, NAMES
from b41_bank import VIDEO, images, extract
from b422_bank import IDX, fill

ROOT = Path('b42')
OUT = Path('b43')
TIMES = np.r_[VIDEO,np.full(4,5/8)]
MODEL = json.loads((ROOT/'weights.json').read_text())


def anonymous(z,hom):
    # Exact pinhole projection and inverse without rounding, identity order then discarded.
    xy1 = np.concatenate([z,np.ones_like(z[...,:1])],axis=-1)
    recon = []
    for h in hom:
        uv1 = xy1@h.T
        uv1 /= uv1[...,2:]
        xyz = uv1@np.linalg.inv(h).T
        recon.append(xyz[...,:2]/xyz[...,2:])
    xy = np.mean(recon,axis=0)
    np.testing.assert_allclose(xy,z,atol=1e-10,rtol=0)
    return np.take_along_axis(xy,xy[...,0].argsort(axis=1)[...,None],axis=1)


def controls(j,idx):
    with np.load(ROOT/f'transfer{j}.npz') as f,np.load(ROOT/f'locked{j}.npz') as g:
        inputs = {k:f[k][idx] for k in ('params','amplitude','truth','hom','seed','mix','restored','valid','poly','vertices')}
        inputs['kind'] = int(f['kind'])
        inputs['locked'] = g['centers'][idx]
    return inputs


def exact(inputs,remove_offset=False):
    z = []
    feasible = []
    for p,amp,y,h in zip(inputs['params'],inputs['amplitude'],inputs['truth'],inputs['hom']):
        q = (p,amp*0 if remove_offset else amp,inputs['kind'])
        xyz = trajectory(TIMES,q,P[y])
        np.testing.assert_array_equal(xyz[:5,:,0].argsort(1),np.tile(np.arange(3),(5,1)))
        np.testing.assert_array_equal(xyz[5:10,:,0].argsort(1),np.tile(P[y],(5,1)))
        z.append(anonymous(xyz,h))
        if remove_offset:
            path = trajectory(np.arange(-300,801)*.002,q,P[y])
            d = np.linalg.norm(path-np.roll(path,1,axis=1),axis=-1).min()
            v = np.diff(path,axis=0)/.002
            a = np.diff(v,axis=0)/.002
            feasible.append(bool(d>.120 and np.linalg.norm(v,axis=-1).max()<1.65 and
                            np.linalg.norm(a,axis=-1).max()<8 and abs(path[:,:,0]).max()<.735))
    return np.stack(z),feasible


def score(c):
    x,ok = bank(c)
    assert ok.all()
    values = torch.from_numpy(x)/torch.Tensor(MODEL['scale'])
    w = torch.Tensor(MODEL['selected']['w'])
    ll = logits(values,w)
    phase = x[:,:,:,[5,8,10]].sum(3).min(2).argmin(1)
    top = ll.topk(2).values
    return dict(learned=ll.argmax(1).numpy().reshape(-1,4),phase=phase.reshape(-1,4),
                split=dp(c).reshape(-1,4),gap=(top[:,0]-top[:,1]).numpy().reshape(-1,4))


def heads(d):
    return {k:v for k,v in d.items() if k!='gap'}


def pack(a):
    return ''.join(str(int(k)) for k in a)


def full_counts(archive):
    wrong = archive['learned']!=archive['truth'][:,:,None]
    keep = archive['common']
    report = dict(released=int(keep.sum()),trials=int(keep.sum()*4),errors=int(wrong[keep].sum()),
                  recurrence=np.bincount(wrong[keep].sum(1),minlength=5).tolist())
    for name in ('phase','split'):
        other = archive[name]!=archive['truth'][:,:,None]
        report[name] = dict(help=int((wrong&~other)[keep].sum()),harm=int((~wrong&other)[keep].sum()))
    return report


def reimage(inputs):
    restored = []
    for i,seed in enumerate(inputs['seed']):
        p = inputs['params'][i]
        amp = inputs['amplitude'][i]
        y = inputs['truth'][i]
        h = inputs['hom'][i]
        poly = inputs['poly'][i,:inputs['vertices'][i]]
        pair = []
        for factor in (1,0):
            frames = images(seed,(p,factor*amp,inputs['kind']),P[y],h,poly,True,trajectory,locked=True)[0][IDX]
            c = extract(frames,h,3)[0]
            pair.append(fill(c,frames,h))
        np.testing.assert_allclose(pair[0],inputs['locked'][i])
        np.testing.assert_array_equal(pair[0][:10],pair[1][:10])
        restored.append(pair[1])
    return np.stack(restored)


def ablate(b,locked):
    # Frozen costs, one feature removed per diagnostic. No new threshold or weight fit.
    w = torch.Tensor(MODEL['selected']['w'])
    scale = torch.Tensor(MODEL['scale'])
    ideal = torch.from_numpy(bank(b['exact'])[0][::4])/scale
    path = (ideal@w).argmin(2)
    selected = ideal[torch.arange(len(ideal))[:,None],torch.arange(6),path]*w
    ids = torch.arange(len(ideal))
    delta = (selected[ids,b['truth']]-selected[ids,b['original_learned'][:,0]]).numpy()
    b['cost_delta'] = delta
    drop = {}
    for k,name in enumerate(NAMES):
        wt = w.clone()
        wt[k] = 0
        right = logits(ideal,wt).argmax(1).numpy()==b['truth']
        drop[name] = dict(exact_fixed=int(right.sum()),largest_penalty=int((delta.argmax(1)==k).sum()),
                          mean_delta=float(delta[:,k].mean()),locked_errors=0)
    for i,j in enumerate(IDS):
        mask = locked['common'][i]
        y = locked['truth'][i,mask,None]
        with np.load(ROOT/f'locked{j}.npz') as src:
            rows,ok = bank(src['centers'][mask])
        assert ok.all()
        x = torch.from_numpy(rows)/scale
        np.testing.assert_array_equal(logits(x,w).argmax(1).numpy().reshape(-1,4),locked['learned'][i,mask])
        for k,name in enumerate(NAMES):
            wt = w.clone()
            wt[k] = 0
            pred = logits(x,wt).argmax(1).numpy().reshape(-1,4)
            drop[name]['locked_errors'] += int((pred!=y).sum())
    return drop


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    archives = []
    for name in ('transfer_policy','locked_transfer'):
        with np.load(ROOT/(name+'.npz')) as f:
            archives.append({k:f[k] for k in ('seed','truth','common','learned','phase','split')})
    orig,locked = archives
    for k in ('seed','truth','common'):
        np.testing.assert_array_equal(orig[k],locked[k])
    mask = orig['common']&(orig['learned']!=orig['truth'][:,:,None]).all(2)
    assert mask.sum()==15
    records, batches = [],[]
    for i,j in enumerate(IDS):
        idx = np.where(mask[i])[0]
        if not len(idx):
            continue
        inp = controls(j,idx)
        np.testing.assert_array_equal(inp['seed'],orig['seed'][i,idx])
        np.testing.assert_array_equal(inp['truth'],orig['truth'][i,idx])
        truth = inp['truth'][:,None]
        pristine,_ = exact(inp)
        removed,feasible = exact(inp,True)
        base = inp['restored']
        scores = dict(original=score(base),locked=score(inp['locked']),exact=score(pristine),no_offset=score(removed))
        scores['no_offset_locked'] = score(reimage(inp))
        for key,src in [('original',orig),('locked',locked)]:
            for k,val in heads(scores[key]).items():
                np.testing.assert_array_equal(val,src[k][i,idx])
        for key,frames in [('exact_video',slice(0,10)),('exact_pilot',slice(10,11)),
                           ('exact_second',slice(11,15)),('exact_both',slice(10,15))]:
            c = base.copy()
            c[:,frames] = pristine[:,frames]
            scores[key] = score(c)
        for r,slot in enumerate(idx):
            record = dict(run=j,slot=int(slot),seed=int(inp['seed'][r]),truth=int(truth[r,0]),
                          mix=float(inp['mix'][r]),no_offset_feasible=feasible[r],
                          split_frames=int((~inp['valid'][r].any(1)).sum()),
                          min_gap=float(scores['original']['gap'][r].min()))
            for key,res in scores.items():
                for k,val in heads(res).items():
                    record[key+'_'+k] = pack(val[r])
            records.append(record)
        batches.append(dict(seed=inp['seed'],truth=inp['truth'],exact=pristine,no_offset=removed,
                            no_offset_feasible=np.asarray(feasible),
                            **{key+'_'+k:v for key,res in scores.items() for k,v in res.items()}))
    b = {k:np.concatenate([row[k] for row in batches]) for k in batches[0]}
    report = dict(original=full_counts(orig),locked=full_counts(locked),selected=len(records),
                  no_offset_feasible=int(b['no_offset_feasible'].sum()),selected_counts={})
    for k,arr in b.items():
        if k.endswith(('_learned','_split','_phase')):
            valid = b['no_offset_feasible'] if k.startswith('no_offset_') else np.ones(len(arr),bool)
            wrong = (arr!=b['truth'][:,None])[valid]
            report['selected_counts'][k] = dict(errors=int(wrong.sum()),all_wrong=int(wrong.all(1).sum()),
                all_right=int((~wrong).all(1).sum()),same_as_original=int((arr[valid]==b['original_learned'][valid]).all(1).sum()))
    report['consistent_wrong'] = int((b['original_learned']==b['original_learned'][:,:1]).all(1).sum())
    report['gap_min_median_max'] = np.percentile(b['original_gap'],[0,50,100]).tolist()
    report['swapped_pairs'] = int(((P[b['truth']]!=P[b['original_learned'][:,0]]).sum(1)==2).sum())
    report['ablation'] = ablate(b,locked)
    np.savez_compressed(OUT/'cases.npz',**b)
    with (OUT/'cases.csv').open('w',newline='',encoding='utf-8') as f:
        out = csv.DictWriter(f,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    (OUT/'cases.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['selected_counts']['no_offset_locked_learned'],report['ablation'])


if __name__=='__main__':
    main()
