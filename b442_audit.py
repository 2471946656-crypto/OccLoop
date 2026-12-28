"""Offline sensitivity analyses only. Exact simulator positions are not policy inputs in trials."""
import json
import numpy as np
import torch
from b442_bank import (TEST,RECHECK,NEW,FAMILIES,OUT,P,TIMES,file,scenario,path,old_path)
from b442_policy import JointPolicy
from b44_bank import extract,fill
from b44_evidence import RULES


def ideal(p,y,fn):
    true = fn(TIMES[:12],p,P[y])
    order = true[:,:,0].argsort(1)
    sorted_xyz = np.take_along_axis(true,order[:,:,None],1)
    fixed = sorted_xyz.copy()
    # Oracle exterior association: order by the assigned entrance/exit lane for the whole track.
    fixed[:5] = true[:5]
    fixed[5:10] = true[5:10,P[y]]
    return sorted_xyz,fixed,bool((order[:5]!=np.arange(3)).any() or (order[5:10]!=P[y]).any())


def generate():
    torch.set_num_threads(2)
    model = JointPolicy()
    items = []
    for j in [*TEST,*RECHECK]:
        with np.load(file(j)) as f:
            fn = path if j in TEST else old_path
            obs,tracks,swaps = map(np.stack,zip(*(ideal(p,y,fn) for p,y in zip(f['params'],f['truth']))))
            pred,_ = model(obs)
            corrected = pred['joint'].copy()
            if swaps.any():
                alt,_ = model(tracks[swaps])
                corrected[swaps] = alt['joint']
            # Re-extract every frame from archived pixels. Restore is per-frame and cannot vote.
            frames,hom = f['frames'],f['hom']
            values = [extract(a,h,3) for a,h in zip(frames,hom)]
            centers,views = map(np.stack,zip(*values))
            np.testing.assert_array_equal(views,f['valid'])
            np.testing.assert_allclose(centers,f['centers'],atol=1e-12,rtol=0)
            restored = np.stack([fill(c,a,h) for c,a,h in zip(centers,frames,hom)])
            np.testing.assert_allclose(restored,f['restored'],atol=1e-12,rtol=0)
            items.append(dict(clean=pred['joint'],clean_old=pred['b44'],clean_dp=pred['fitted'],
                              clean_geometry=pred['expanded'],gt_track=corrected,cross=swaps,
                              recovered=(~views.any(2)).sum(1),attempt=f['attempt']))
        if j%16==15:
            print(j+1,flush=True)
    return {k:np.stack([x[k] for x in items]) for k in items[0]}


def report(b,a,idx):
    keep = b['common'][idx]
    y = b['truth'][idx][keep]
    old = b['b44'][idx][keep]!=y[:,None]
    pred = b['joint'][idx][keep]
    err = pred!=y[:,None]
    repeat = err.all(1)
    noiseless = a['clean'][idx][keep]!=y
    fixed = a['gt_track'][idx][keep]!=y
    cross = a['cross'][idx][keep]
    supported = np.stack([b[k][idx][keep]==y[:,None] for k in RULES],-1).any(-1)
    uncertain = (b['ok'][idx][keep] & (b['prob'][idx][keep].max(2)>.99))
    return dict(scenes=int(keep.sum()),first_errors=int(err[:,0].sum()),persistent=int(repeat.sum()),
                persistent_old_rescued=int((old.all(1)&~repeat).sum()),
                persistent_old_harmed=int((~old.all(1)&repeat).sum()),
                persistent_no_top10_any_draw=int((~supported.any(1)&repeat).sum()),
                persistent_top10_every_draw=int((supported.all(1)&repeat).sum()),
                first_correct_if_exact=int((err[:,0]&~noiseless).sum()),
                first_harmed_if_exact=int((~err[:,0]&noiseless).sum()),
                persistent_still_wrong_exact=int((repeat&noiseless).sum()),
                persistent_still_wrong_oracle_track=int((repeat&fixed).sum()),
                exterior_order_changed=int(cross.sum()),clean_wrong_among_changed=int((cross&noiseless).sum()),
                clean_corrected_if_oracle_track=int((noiseless&~fixed).sum()),
                clean_harmed_if_oracle_track=int((~noiseless&fixed).sum()),
                clean_errors={k:int((a[k][idx][keep]!=y).sum()) for k in
                              ('clean','clean_old','clean_dp','clean_geometry','gt_track')},
                overconfident_all_wrong=int((uncertain.all(1)&repeat).sum()),
                lost_measurements=int((~b['ok'][idx][keep]).sum()),
                max_attempts=int(a['attempt'][idx].max())+1)


def main():
    out = generate()
    np.savez_compressed(OUT/'audit.npz',**out)
    with np.load(OUT/'policy.npz') as f:
        b = {k:f[k] for k in [*RULES,'b44','joint','truth','common','ok','prob']}
    parts = dict(unseen=TEST,repeat=RECHECK)
    parts.update({k:[j for j in [*TEST,*RECHECK] if scenario(j)==k] for k in NEW+FAMILIES})
    stats = {k:report(b,out,idx) for k,idx in parts.items()}
    (OUT/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats['unseen'])


if __name__=='__main__':
    main()
