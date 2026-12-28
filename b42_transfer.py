"""Retrospective cross-generator replay, no updates. Older images have already been examined."""
from b422 import ROOT,json,np,compare,dp,interval,torch
from b422_bank import IDX,fill


def replay():
    torch.set_num_threads(2)
    model = json.loads((ROOT/'weights.json').read_text())
    with np.load('b41/matched_policy.npz') as f:
        mask = f['common']
    report = {}
    for domain in ('source','cycloid'):
        rows = []
        for j in range(16):
            if domain=='source':
                file = f'b41/matched_{j:02d}.npz'
                keep = np.r_[mask[j,:80],mask[j,160:]]
            else:
                file = f'b41/combined_{j+16:02d}.npz'
                keep = mask[j,80:160]
            with np.load(file) as f:
                c = f['centers'][:,IDX]
                frames = f['frames'][:,IDX]
                z = np.stack([fill(x,p,h) for x,p,h in zip(c,frames,f['hom'])])
                pred = dict(original=dp(c),split=dp(z),**compare(z,model))
                rows.append(dict(seed=f['seed'],truth=f['truth'],common=keep,restored=z,
                                 **{k:v.reshape(-1,4) for k,v in pred.items()}))
        b = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
        np.savez_compressed(ROOT/f'{domain}_replay.npz',**b)
        losses = {k:((b[k]!=b['truth'][:,:,None])*b['common'][:,:,None]).sum((1,2)) for k in pred}
        report[domain] = dict(trials=int(b['common'].sum()*4),errors={k:int(v.sum()) for k,v in losses.items()},
                              saved={k:interval(v-losses['learned']) for k,v in losses.items()})
        print(domain,report[domain],flush=True)
    (ROOT/'replay.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    replay()
