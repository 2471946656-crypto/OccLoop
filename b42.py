"""Prospective matched-list evaluation, plus explicitly offline upper bounds."""
from b42_fit import ROOT,COUNT,sequence,np,json,dataset,select,torch
from b42_bank import TEST,release
from b39 import interval


def replay(j,c,pred,models,length=4,flip=False,irregular=False):
    mode = sequence(j,length,flip)
    if irregular:
        mode = np.random.default_rng(424200+j).permutation(mode)
    index = np.arange(COUNT),mode
    z = c[index]
    acts,diag = select(z[:,:5],z[:,10],models)
    with np.load(ROOT/f'run{j:02d}.npz') as f:
        return dict(**acts,**diag,mode=mode,seed=f['seed'],truth=f['truth'],common=release(j),pred=pred[index])


def summarize(bank,mask=True):
    keep = bank['common']&mask
    pairs = bank['pred']!=bank['truth'][:,:,None,None]
    gain = pairs[:,:,:,0].astype(int)-pairs[:,:,:,1]
    rows,losses = {},{}
    for k in ('fixed','late','geometry','tree','refit','b402','rolling','instant','blind_gate',
              'geometric','direct','risk'):
        a = bank[k].astype(bool)
        err = np.where(a[:,:,None],pairs[:,:,:,1],pairs[:,:,:,0])
        cnt = (err*keep[:,:,None]).sum((1,2))
        losses[k] = cnt
        sel = keep&a
        rows[k] = dict(errors=int(cnt.sum()),switches=int(sel.sum()),first=int(err[keep,0].sum()),
                       failed=int((np.where(a[:,:,None],bank['pred'][:,:,:,1],bank['pred'][:,:,:,0])[keep]<0).sum()),
                       rescued=int((gain[sel]>0).sum()),harmed=int((gain[sel]<0).sum()))
    saved = {k:interval(v-losses['risk']) for k,v in losses.items() if k!='risk'}
    proposal = keep&(bank['b402']==1)
    veto = proposal&(bank['risk']==0)
    m = proposal.sum(1)
    expected = (losses['b402']-losses['fixed'])*veto.sum(1)/m.clip(min=1)
    net = gain.sum(2)
    return dict(released=int(keep.sum()),trials=int(keep.sum()*4),results=rows,saved=saved,
                passed=all(saved[k][1]>0 for k in ('fixed','b402','rolling','refit')),
                memory_supported=saved['instant'][1]>0,
                random_veto_net=float(expected.sum()),veto_count=int(veto.sum()),
                veto_help=int((gain[veto]<0).sum()),veto_harm=int((gain[veto]>0).sum()),
                beneficial=int((net[keep]>0).sum()),bad=int((net[keep]<0).sum()),
                oracle_net=int(net[keep].clip(min=0).sum()),
                restricted_oracle_net=int(net[proposal].clip(min=0).sum()),
                per_draw_oracle_net=int((gain[keep]>0).sum()),
                adjusted_expected=float(4*np.nansum(bank['value_risk'][proposal])),
                original_expected=float(4*np.nansum(bank['forecast'][proposal])))


def evaluate():
    torch.set_num_threads(2)
    models = json.loads((ROOT/'models.json').read_text())
    cache = {j:dataset(j)[:2] for j in TEST}
    result = {}
    for name,length in [('primary',4),('reverse',4),('one',1),('eight',8),('twenty',20),('forty',40),('random',4)]:
        runs = [replay(j,*cache[j],models,length,name=='reverse',name=='random') for j in TEST]
        bank = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
        result[name] = summarize(bank)
        if name=='primary':
            np.savez_compressed(ROOT/'policy.npz',**bank)
            for i,k in enumerate(('minus','plus')):
                result[k] = summarize(bank,bank['mode']==i)
            for i in range(4):
                result[f'position{i}'] = summarize(bank,np.arange(COUNT)%4==i)
            print(result[name],flush=True)
        else:
            print(name,result[name]['results']['risk'],result[name]['saved']['fixed'],flush=True)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    evaluate()
