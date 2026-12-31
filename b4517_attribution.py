"""B45.17. Inspect identical-clock answers before attributing a gain to the planner.

This is a post-score diagnostic on the published outcomes. Held-out cases
never change the controller, action, release rule, model or scoring code.
"""
import sys
import numpy as np
from b4517_review import ROOT,SCORE,checked,DP,CLOCKS,MAIN,METHODS,same
from b4517_cloud import inputs,sha
from b4517_tables import W,write


def load(key,keep,out):
    path=ROOT/(key+'_labels.npz')
    assert out['labels'][path.name]==sha(path)
    arm=key[-1]
    c=CLOCKS[arm].index(MAIN if arm=='L' else W)
    with np.load(ROOT/(key+'_potential.npz')) as d,np.load(path) as y:
        return dict(policy=d['policies'][keep,:,:,METHODS.index(DP)],clock=d['choices'][keep,c],
                    address=d['address'][keep],mask=d['mask'][keep],
                    valid=(d['cuts'][keep]&3)==0,truth=y['truth'][keep])


def inspect(left,right,j):
    same(left['truth'],right['truth'])
    a=left['policy'][:,j]
    b=right['policy'][:,j]
    t=left['truth'][:,j]
    m,n=left['mask'][:,j],right['mask'][:,j]
    x=a[:,:,0]!=t
    y=b[:,:,0]!=t
    return dict(n=t.size,changed_query=int((left['address'][:,j]!=right['address'][:,j]).sum()),
                packets_with_changed_paths=int((left['valid'][:,j]!=right['valid'][:,j]).any(2).sum()),
                changed_mask=int((m!=n).sum()),changed_reply0=int((a[:,:,0]!=b[:,:,0]).sum()),
                changed_reply1=int((a[:,:,1]!=b[:,:,1]).sum()),
                changed_error_count=int((x.sum(1)!=y.sum(1)).sum()),
                left_errors=int(x.sum()),right_errors=int(y.sum()))


def cross(left,right):
    """Exact two-action replacement identity, using both possible swap orders."""
    idx=np.arange(len(left['clock']))
    def errors(d,clock):
        return d['policy'][idx,clock,:,0]!=d['truth'][:,0]
    s,t=left['clock'],right['clock']
    ll,lr,rl,rr=[errors(q,z) for q in (left,right) for z in (s,t)]
    for x,y in [(ll,lr),(rl,rr)]:
        same(x[s==t],y[s==t])
    net=int(rr.sum())-int(ll.sum())
    timing=int(rr.sum())-int(rl.sum())
    decoding=int(rl.sum())-int(ll.sum())
    assert timing+decoding==net
    return dict(choices=len(idx),identities=ll.size,changed_clock=int((s!=t).sum()),
                left_left=int(ll.sum()),left_right=int(lr.sum()),right_left=int(rl.sum()),right_right=int(rr.sum()),
                changed_on_left_clock=int((ll!=rl).sum()),changed_on_right_clock=int((lr!=rr).sum()),
                net=net,schedule_then_decoder=timing,remaining=decoding,
                decoder_then_schedule=int(rr.sum())-int(lr.sum()),last=int(lr.sum())-int(ll.sum()))


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Keep assertions enabled, optionally --write')
    bound=inputs()
    result=checked(ROOT/'results.json',SCORE)
    assert result['methods']==bound['methods']==METHODS
    with np.load(ROOT/'design.npz') as f:
        keep=f['keep']
    records,swap=[],[]
    for law in ('F','D','FT','DT'):
        for state in 'CJ':
            def key(f,a):
                return law+f+state+a
            cases={key(f,a):load(key(f,a),keep,result) for f in 'GTXH' for a in 'WL'}
            pairs=[(key(f,'L'),key(f,'W')) for f in 'GTXH']
            pairs+=[(key('T',a),key(f,a)) for f in 'GXH' for a in 'LW']
            for l,r in pairs:
                left,right=cases[l],cases[r]
                pair=dict(law=law,state=state,left=l,right=r)
                for j,c in enumerate('NAB'):
                    records.append(dict(**pair,clock=c,**inspect(left,right,j)))
                s=cross(left,right)
                if r[-1]!=l[-1]:
                    same([s[k] for k in ('right_right','right_left','left_right','left_left')],
                         result['corners'][l[:-1]]['release'])
                swap.append(dict(**pair,**s))
    assert len(records)==240 and len(swap)==80
    write('matched',records,bool(sys.argv[1:]))
    write('swaps',swap,bool(sys.argv[1:]))
    print('B4517_ATTRIBUTION',sum(t['n'] for t in records),
          [sum(t[x] for t in records) for x in ('changed_query','packets_with_changed_paths',
             'changed_mask','changed_reply0','changed_reply1','changed_error_count')])


if __name__=='__main__':
    main()
