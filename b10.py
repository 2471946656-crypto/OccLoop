"""Causal protected recurrent memory and matched classical controls."""
from pathlib import Path
import csv
import json
import numpy as np
from b09 import match, release, choose, P

ROOT = Path('b10')


def read(start,repair=False,spread=False):
    with np.load(ROOT/f'rgb{start}.npz') as f:
        ref = f['entry'].mean((3,4))
        views = f['exit'].mean((4,5))
    obs = views.mean(2)
    x = (obs-obs.mean(2,keepdims=True))/10
    disagreement = np.abs(views[:,:,0]-views[:,:,1]).max((2,3))
    shift = np.abs(obs.mean(2)-ref.mean(2)).max(2)
    score = np.maximum(disagreement/12,shift/4)
    if repair:
        # Only a single-camera burst can be localized from disagreement.
        # Select the sample that best preserves the closed group RGB sum.
        idx = np.where(disagreement>12)
        lane = np.abs(views[idx][:,0]-views[idx][:,1]).max(2).argmax(1)
        old = obs[idx]
        j = np.arange(len(lane))
        choices = views[idx][j,:,lane]
        other = old.sum(1)-old[j,lane]
        cost = ((choices+other[:,None]-ref[idx].sum(1)[:,None])**2).sum(2)
        old[j,lane] = choices[j,cost.argmin(1)]
        obs[idx] = old
        x = (obs-obs.mean(2,keepdims=True))/10
    if spread:
        excess = (np.ptp(obs,axis=2)-np.ptp(ref,axis=2)).max(2)
        score = np.maximum(score,excess/30)
    return (ref,obs,x),score


def truth(start):
    with np.load(ROOT/f'{start}.npz') as f:
        return (f['truth'][:,None]==P).all(2).argmax(1).reshape(-1,40)


def forecast(data,method):
    (_,_,x),score = data
    n,times = x.shape[:2]
    with np.load('b09/weights0.npz') as f:
        w,u,o = f.values()
    h = np.zeros((n,9,8))
    head = np.tile(o,(n,1,1))
    slow = head.copy()
    checkpoint = [a.copy() for a in (h,head,slow)]
    # Four B09 experts including zero correction.
    level = np.zeros((n,4,3,3))
    speed = level.copy()
    alpha,beta,reset = [np.array(a)[None,:,None,None] for a in
        ([.2,0,.7,.35],[.08,0,0,.15],[1.25,np.inf,100,.65])]
    loss = np.zeros((n,5))
    out = []
    alarm = score>1
    rolls = np.zeros_like(alarm)
    gated = method not in ('plain','ungated')
    repair = method.startswith('repair')
    spread = method.startswith('spread')
    bank = method in ('plain','bank','repair_bank','spread_bank')
    def predict(state):
        hidden,fast,long = state
        readout = fast if method=='single' else .65*fast+.35*long
        return (hidden@readout).reshape(n,3,3)
    for t in range(times):
        frame = x[:,t]
        accept = ~alarm[:,t] if gated else np.ones(n,bool)
        if repair:
            # Bounded influence for shared-view anomalies, no freeze.
            accept[:] = True
            frame = np.clip(frame,-1.8,1.8)
        rnn = predict((h,head,slow))
        classical = level+speed
        experts = np.concatenate([classical,rnn[:,None]],1)
        count = 4 if bank else 5
        weights = np.exp(-4*loss[:,:count])
        weights /= weights.sum(1,keepdims=True)
        out.append((experts[:,:count]*weights[:,:,None,None]).sum(1))
        # Forecast already emitted. All updates can only affect later groups.
        error = ((experts-frame[:,None])**2).mean((2,3))
        loss = np.where(accept[:,None],.65*loss+error,loss)
        delta = frame[:,None]-classical
        jump = error[:,:4,None,None]>reset
        level = np.where(accept[:,None,None,None],classical+np.where(jump,.85,alpha)*delta,level)
        speed = np.where(accept[:,None,None,None],np.where(jump,0,.85*speed+beta*delta),speed)
        if bank:
            continue
        # Compare the saved state and active state using only this observed frame.
        saved_error = ((predict(checkpoint)-frame)**2).mean((1,2))
        rollback = accept & (error[:,4]>saved_error+.35) & (error[:,4]>1)
        if repair or spread:
            rollback = (~alarm[:,t]) & (error[:,4]>saved_error+.08) & (error[:,4]>.35)
        if method in ('no_rollback','repair_off','spread_off'):
            rollback[:] = False
        rolls[:,t] = rollback
        for a,saved in zip((h,head,slow),checkpoint):
            a[rollback] = saved[rollback]
        target = frame.reshape(n,9,1)
        grad = (h.transpose(0,2,1)@(target-h@head))/9
        head[accept] += .10*grad[accept]
        if method!='single':
            slow[accept] += .04*(head[accept]-slow[accept])
        h[accept] = np.tanh(target[accept]@w+h[accept]@u)
        trusted = accept & (error[:,4]<.55)
        for a,saved in zip((h,head,slow),checkpoint):
            saved[trusted] = a[trusted]
    return np.stack(out,1),alarm,rolls


def run(start,names,tag):
    pairs = [(read(80000,q),read(start,q)) for q in [False,True]]
    pairs.append((read(80000,True,True),read(start,True,True)))
    yd = truth(80000)
    stats,errors,common = {},{},{}
    common_cut = choose(pairs[0][0][0],yd,forecast(pairs[0][0],"plain")[0])[2]
    with (ROOT/f'{tag}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['episode','step','method','truth','pred','release','event','alarm','rollback','gap','post'])
        for name in names:
            dev,test = pairs[2 if name.startswith('spread') else int(name.startswith('repair'))]
            cut = choose(dev[0],yd,forecast(dev,name)[0])[2]
            bias,alarm,roll = forecast(test,name)
            pred,gap = match(test[0],bias)
            keep = release(gap,cut)
            y = truth(start)
            event = np.load(ROOT/f'events{start}.npy')
            dirty = event>0
            post = np.zeros_like(dirty)
            for j in (1,2,3):
                post[:,j:] |= dirty[:,:-j]
            post &= ~dirty
            wrong = pred!=y
            common[name] = int((wrong&release(gap,common_cut)).sum())
            errors[name] = (wrong&keep).sum(1)
            stats[name] = dict(cut=cut,wrong=int(errors[name].sum()),total=int(wrong.sum()),
                post_wrong=int((wrong&post).sum()),rolls=int(roll.sum()),
                bad_rolls=int((roll&dirty).sum()))
            for i,t in np.ndindex(pred.shape):
                writer.writerow([i,t,name,y[i,t],pred[i,t],int(keep[i,t]),event[i,t],
                                 int(alarm[i,t]),int(roll[i,t]),gap[i,t],int(post[i,t])])
    alarm = pairs[0][1][1]>1
    stats['detection'] = dict(dirty=int(dirty.sum()),hit=int((alarm&dirty).sum()),
        fp=int((alarm&~dirty).sum()),post=int(post.sum()))
    for name in names:
        d = errors[name]-errors['full']
        draws = np.random.default_rng(10).choice(d,(10000,len(d)))
        stats[name]['ci'] = np.percentile(draws.mean(1)/32,[2.5,97.5]).tolist()
    for name in ['repair_bank','repair_off','plain']:
        d = errors[name]-errors['repair_full']
        draws = np.random.default_rng(10).choice(d,(10000,len(d)))
        stats[name]['vs_repair'] = np.percentile(draws.mean(1)/32,[2.5,97.5]).tolist()
    alarm = pairs[2][1][1]>1
    stats['spread_detection'] = dict(hit=int((alarm&dirty).sum()),fp=int((alarm&~dirty).sum()))
    stats['common_cut'] = dict(value=common_cut,wrong=common)
    for name in ['spread_bank','spread_off','plain']:
        d = errors[name]-errors['spread_full']
        draws = np.random.default_rng(10).choice(d,(10000,len(d)))
        stats[name]['vs_spread'] = np.percentile(draws.mean(1)/32,[2.5,97.5]).tolist()
    (ROOT/f'{tag}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(tag,[(k,v['wrong'],v['total'],v['post_wrong'],v['rolls'],v.get('vs_repair')) for k,v in stats.items() if k.startswith('spread_') and 'wrong' in v],stats['spread_detection'],common)


NAMES = ['plain','bank','full','ungated','single','no_rollback','repair_bank','repair_full','repair_off','spread_bank','spread_full','spread_off']
if __name__=='__main__':
    run(81000,NAMES,'primary')
    run(84000,NAMES,'stress')
