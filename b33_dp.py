"""Post hoc strengthened baseline. Minimize integrated squared acceleration."""
from b33 import np, GRID, PERM, INV, load, acquire, release, compare, ROOT, BANKS, json


def smooth(z,ticks,points):
    n = len(z)
    seq = np.concatenate([z[:,3:5],points,z[:,5:7]],1)
    times = np.column_stack([np.tile([-.3,-.2],(n,1)),GRID[ticks],np.tile([1.2,1.3],(n,1))])
    state = np.full((n,6,6),np.inf)
    state[:,0,0] = 0
    for j in range(1,seq.shape[1]):
        dt = (times[:,j]-times[:,j-1])[:,None,None,None,None]
        v = (seq[:,j][:,None,PERM]-seq[:,j-1][:,PERM][:,:,None])/dt
        if j>1:
            new = np.empty_like(state)
            for m in range(6):
                change = v[:,m,None]-prev[:,:,m,None]
                cost = (change**2).sum((3,4))*2/(dt+last)[:,:,:,0,0]
                new[:,m] = (state[:,:,m,None]+cost).min(1)
            state = new
        last,prev = dt,v
    return state.diagonal(axis1=1,axis2=2)[:,INV]


def audit(base):
    data = np.genfromtxt(ROOT/f'{base}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    z,x,y = load(base)
    results = {}
    rows = []
    for k in (3,5):
        for mode in ('loss','noise','clean'):
            sigma = np.full(len(z),(.012 if base==420000 else .024) if mode!='clean' else 0.)
            ticks,p,lost = acquire(x,k,np.zeros(len(z),int),sigma,mode=='loss',base+k)
            cost = smooth(z,ticks,p)
            pred = cost.argmin(1)
            gap = np.diff(np.sort(cost)[:,:2],axis=1).ravel()
            keep = release(gap)
            wrong = (pred!=y)&keep
            diff = {}
            for method in ('memory','memory_active'):
                r = data[(data['method']==method)&(data['mode']==mode)&(data['k']==k)]
                np.testing.assert_array_equal(r['truth'],y)
                np.testing.assert_array_equal(r['lost_slot'],lost)
                diff[method] = compare(wrong.astype(int)-(r['prediction']!=y)*r['release'])
            results[f'{k}_{mode}'] = dict(wrong=int(wrong.sum()),forced=int((pred!=y).sum()),saved=diff)
            rows.append(np.column_stack([r['seed'],np.full(len(z),k),np.full(len(z),['loss','noise','clean'].index(mode)),
                                         y,pred,keep,cost]))
    np.savetxt(ROOT/f'dp{base}.csv',np.concatenate(rows),delimiter=',',fmt=['%d']*6+['%.10g']*6,
               header='seed,k,mode,truth,pred,release,c0,c1,c2,c3,c4,c5',comments='')
    print(base,[(m,v['wrong'],v['saved']['memory_active']) for m,v in results.items()])
    return results


if __name__=='__main__':
    (ROOT/'dp.json').write_text(json.dumps({b:audit(b) for b in BANKS[1:]},indent=2)+'\n')
