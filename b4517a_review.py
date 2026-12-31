"""Independent B45.17a table reconstruction, from responses and observed labels only.

No scoring or simulation imports. All comparisons start with the released
group, never with pooled frames. Single inversions are averaged over all
four preassigned positions, including invisible ones and unqueried ones.
"""
import argparse
import csv
from decimal import Decimal,localcontext
from fractions import Fraction
from hashlib import sha256
import json
import math
import numpy as np
from b4517a_core import ROOT,load,path,bound,same

N=720
METHODS=dict(G='one_guard_dp',P='one_pair',L='one_local',B='one_blind')
ORDER='G G0 P P0 L L0 B'.split()
COMPARE='G/G0 P/P0 L/L0 P/G P/B P/L'.split()


def array_hash(arr):
    return sha256(arr.astype('<i4').tobytes(order='C')).hexdigest()


def fingerprint(file):
    """The numerical content, without ZIP headers or compression settings."""
    h=sha256()
    with np.load(file,allow_pickle=False) as z:
        for k in sorted(z):
            a=z[k]
            assert a.dtype.kind in 'biuf' and np.isfinite(a).all()
            h.update((k+'|'+a.dtype.str+'|'+str(a.shape)+'\n').encode('ascii'))
            h.update(a.tobytes(order='C'))
    return h.hexdigest()


def resample(delta,idx):
    engine=np.random.Generator(np.random.PCG64([451722,idx])).bit_generator
    limit=(2**64//N)*N
    drop=2**64-limit
    output=[]
    # Generate in chunks unrelated to the scoring implementation. Map to
    # group frequencies before evaluating each of the 20,000 totals.
    for _ in range(80):
        x=engine.random_raw(250*N)
        x=x[x>=drop]
        while x.size<250*N:
            v=engine.random_raw(250*N-x.size)
            x=np.append(x,v[v>=drop])
        draws=(x%np.uint64(N)).astype('i8').reshape(-1,N)
        packed=(draws+N*np.arange(250)[:,None]).ravel()
        freq=np.bincount(packed,minlength=N*250).reshape(250,N)
        output.extend((freq@delta).tolist())
    totals=np.asarray(sorted(output),dtype='i8')
    return int(totals[499]),int(totals[19499]),array_hash(totals)


def sign_test(w,l):
    # Pad the binomial mass from the tail by recurrence.
    m=w+l
    prob=Fraction(1,2**m)
    tail=prob
    for k in range(1,min(w,l)+1):
        prob*=Fraction(m-k+1,k)
        tail+=prob
    return min(1,2*tail)


def check_contrast(row,index,delta,n):
    g=int(np.sum(delta))
    w=int((delta>0).sum())
    l=int((delta<0).sum())
    p=sign_test(w,l)
    low,high,h=resample(delta,index)
    assert int(row['test'])==index+1
    assert (int(row['wins']),int(row['losses']),int(row['ties']))==(w,l,N-w-l)
    with localcontext() as ctx:
        ctx.prec=18
        assert Decimal(row['p'])==Decimal(p.numerator)/p.denominator
    assert (int(row['lo20']),int(row['hi20']))==(low,high)
    assert (row['difference_sha256'],row['bootstrap_sha256'])==(array_hash(delta),h)
    assert int(row['net20'])==g and Fraction(row['net'])==Fraction(g,20) and int(row['n'])==n
    for name,v in [('gain_pp',g),('lo_pp',low),('hi_pp',high)]:
        assert math.isclose(float(row[name]),v*5/n,abs_tol=1.e-13,rel_tol=0.)
    vote='unresolved'
    if p*24<Fraction(1,20):
        if min(g,low,w-l)>0:
            vote='better'
        if max(g,high,w-l)<0:
            vote='worse'
    assert row['verdict']==vote
    return vote


def check_table(row,values):
    for k,v in values.items():
        if isinstance(v,(str,bool)):
            assert row[k]==str(v),(k,row[k],v)
        else:
            assert int(row[k])==int(v),(k,row[k],v)


def law_blocks(law,mask,methods,cells,counts):
    label_file=ROOT/(law+'_labels.npz')
    label={k:v[mask] for k,v in load(label_file).items()}
    names=['address','mask','policies','available','clock','cuts']
    arrays={k:[] for k in names}
    for j in range(20):
        with np.load(path(law,j,True)) as part:
            for k in arrays:
                arrays[k].append(part[k][mask[40*j:40*(j+1)]])
    a={k:np.vstack(v) for k,v in arrays.items()}
    t=label['truth']
    bit=(np.arange(-1,4)[None,None,:,None]==a['address'])
    same(bit,label['status'])
    aligned=1 if law.startswith('F') else 2
    for rig,name in enumerate('CJ'):
        for fault in range(5):
            idx=np.s_[:,rig,fault]
            key=(law,name,fault)
            answer=a['policies'][idx]
            valid=(a['cuts'][idx]%4)==0
            m=a['mask'][idx]
            feasible=np.stack([valid[:,:,j::2].any(2) for j in (0,1)],-1)
            same(feasible[...,0]+2*feasible[...,1],m)
            loss=~np.any(feasible&(t[idx][...,None]==np.arange(2)),2)
            bad=~np.any(feasible[:,:,None,None,:]&(answer[...,None]==np.arange(2)),4)
            groups=int(loss.any(1).sum())
            single=int((feasible.sum(2)==1).sum())
            empty=int((~feasible.any(2)).sum())
            missing=(t[idx]<0)|(m==0)|(~np.isin(answer,[0,1])).any((2,3))
            invalid=(~a['available'][idx])|label['bad_input'][idx]
            gone=label['true_paths'][idx]&~valid
            limit=float(cells[key]['upper'])
            if groups<N:
                tail=math.fsum(math.comb(N,j)*limit**j*(1.-limit)**(N-j)
                                for j in range(groups+1))
                assert abs(tail-.05/40)<1.e-12
            passed=not (groups or bad.any() or missing.any() or invalid.any() or gone.any() or limit>=.01)
            check_table(cells[key],dict(n=2*N,groups=N,singleton=single,ambiguous=2*N-empty-single,
                empty=empty,missing=missing.sum(),invalid=invalid.sum(),excluded=loss.sum(),
                lost_groups=groups,true_paths=label['true_paths'][idx].sum(),
                removed=gone.sum(),outside=bad.sum(),passed=passed))
            assert float(cells[key]['max_error'])==float(label['max_error'][idx].max())
            wrong=a['clock'][:,rig]!=aligned
            twin=label['different_pixels'][idx][:,0]==0
            diff=label['changed_pixels'][idx]
            identical=(answer[:,0]==answer[:,1]).all((1,2))
            identical&=(a['address'][idx][:,0]==a['address'][idx][:,1])
            identical&=(bit[idx][:,0]==bit[idx][:,1])
            opposite=t[idx].sum(1)==1
            check_table(counts[key],dict(n=2*N,missed_pairs=wrong.sum(),equal_pairs=twin.sum(),
                wrong_clock_violations=(wrong&~(twin&opposite&identical)).sum(),
                equal_on_effective=(~wrong&twin).sum(),changed=(diff!=0).sum(),
                changed_pixels=diff.sum(),moved_address=(a['address'][idx]!=a['address'][:,rig,0]).sum(),
                query_on_reversal=bit[idx].sum(),query_on_invisible_reversal=(bit[idx]&(diff==0)).sum(),
                identity_order_changed=(t[idx]!=t[:,rig,0]).sum()))
    risk={}
    for code,method in METHODS.items():
        table=a['policies'][...,methods.index(method),:]
        if code=='B':
            same(table[...,0],table[...,1])
        risk[code]=(table.astype('i2')^t[...,None].astype('i2'))!=0
    return bit,risk


def expectation(bit,err,row):
    # Directly use the probability of receiving "1" in twentieths.
    p=1+18*bit.astype('i8')
    left=err[...,0].astype('i8')
    right=err[...,1].astype('i8')
    total=(20-p)*left+p*right
    control=20*left.sum(1)
    actual=total.sum(1)
    correct=(left>right)
    harm=(left<right)
    exact=np.take_along_axis(err,bit.astype(int)[...,None],axis=2)
    check_table(row,dict(n=bit.size,constant0=left.sum(),query_on_reversal=bit.sum(),
        accurate=exact.sum(),inaccurate=err.sum()-exact.sum(),
        corrected_on_true1=(correct&bit).sum(),damaged_on_true1=(harm&bit).sum(),
        corrected_on_false1=(correct&~bit).sum(),damaged_on_false1=(harm&~bit).sum(),
        expected20=total.sum(),net_vs_fixed20=(control-actual).sum()))
    assert Fraction(row['expected'])==Fraction(int(actual.sum()),20)
    assert Fraction(row['net_vs_fixed'])==Fraction(int((control-actual).sum()),20)
    assert float(row['expected_percent'])==float(Fraction(int(actual.sum())*5,bit.size))
    return actual,control


def review(lock):
    sha,cfg,grid=bound()
    assert sha==lock
    results=json.loads((ROOT/'results.json').read_bytes())
    assert results['bound']==lock and results['methods']==ORDER
    assert results['comparisons']==[k.split('/') for k in COMPARE]
    assert results['law_order']==['F','D','FT','DT'] and results['modes']==['normal','single']
    def rows(key,n):
        data=(ROOT/(key+'.csv')).read_bytes().replace(b'\r\n',b'\n')
        assert sha256(data).hexdigest()==results['tables'][key]
        entries=list(csv.DictReader(data.decode().splitlines()))
        assert len(entries)==n
        return entries
    def unique(k):
        table={(v['law'],v['rig'],int(v['execution'])):v for v in rows(k,40)}
        assert len(table)==40
        return table
    cells=unique('retention')
    counts=unique('execution')
    mask=grid['keep']
    raw={key:law_blocks(key,mask,cfg['policies'],cells,counts) for key in ('F','D','FT','DT')}
    contrasts,errors,mix=rows('contrasts',24),rows('errors',16),rows('mixture',12)
    group=load(ROOT/'groups.npz')
    same(group['seed'],grid['seed'][mask])
    assert group['risk20'].shape==(4,7,720) and group['gain20'].shape==(24,720)
    for key in ['gain20','risk20']:
        assert results[key]==array_hash(group[key])
    better={}
    ix=0
    for pop,laws in [('FD',('F','D')),('FTDT',('FT','DT'))]:
        nets={}
        for mode,sl,n in [('normal',slice(0,1),8),('single',slice(1,5),32)]:
            y=np.column_stack([raw[k][0][:,:,sl].reshape(N,-1) for k in laws])
            costs={}
            for code in METHODS:
                e=np.concatenate([raw[k][1][code][:,:,sl].reshape(N,-1,2) for k in laws],1)
                row=errors.pop(0)
                check_table(row,dict(method=code,mode=mode,population=pop))
                costs[code],costs[code+'0']=expectation(y,e,row)
            same(group['risk20'][ix//6],np.vstack([costs[k] for k in ORDER]))
            for test in COMPARE:
                a,b=test.split('/')
                delta=costs[b]-costs[a]
                same(delta,group['gain20'][ix])
                row=contrasts[ix]
                check_table(row,dict(candidate=a,reference=b,population=pop,mode=mode))
                verdict=check_contrast(row,ix,delta,n*N)
                better[pop,mode,test]=(verdict=='better')
                nets[mode,test]=int(delta.sum())*(32//n)
                ix+=1
        for test in COMPARE:
            a,b=test.split('/')
            x,y=nets['normal',test],nets['single',test]
            row=mix.pop(0)
            check_table(row,dict(population=pop,candidate=a,reference=b,normal_num=x,
                                 single_num=y,denominator=32*N*20))
            if x*y<=0 and x!=y:
                where=Fraction(row['crossing'])
                assert where*(y-x)+x==0 and float(row['cross_percent'])==float(where*100)
            else:
                assert not row['crossing'] and not row['cross_percent']
    assert not (errors or mix) and ix==24
    ok=all(v['passed']=='True' for v in cells.values())
    indist=not any(int(v['wrong_clock_violations']) for v in counts.values())
    assert results['safety']==ok and results['wrong_clock_indistinguishable']==indist
    assert results['learned_dominance']==(ok and indist and all(v for (_,_,k),v in better.items()
                                                              if k in ('P/G','P/B','P/L')))
    for k in 'GPL':
        passes=all(better[p,'single',k+'/'+k+'0'] for p in ('FD','FTDT'))
        assert results['both_images_single_reversal'][k]==(ok and indist and passes)
    report=dict(tables=results['tables'],comparisons=ix,bootstrap_totals=ix*20000,
                hashes={k:fingerprint(ROOT/(k+'.npz')) for k in
                        ['groups','F_labels','D_labels','FT_labels','DT_labels']},
                summary=sha256((ROOT/'results.json').read_bytes()).hexdigest())
    print('B4517A_REVIEW',json.dumps(report,sort_keys=True),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--lock',required=True)
    review(cli.parse_args().lock)
