"""B45.17. Reproducible CSV summaries and the 272 x 864 paired group differences.

Default: read-only audit. --write creates new tables after a full independent
review, and refuses to replace different content.
"""
from collections import Counter
from io import StringIO
from hashlib import sha256
import csv,json,sys
import numpy as np
from b4517_review import (ROOT,BOUND,SCORE,MAIN,DP,CLOCKS,PAIRS,METHODS,TYPES,STATES,
                          FLAT,order,checked,run,same)

W='balance_between16'
CURRENT='current_logit48'
PLUG='plug_logit48'
FISHER='memory_fisher48'
PAIRED='paired_logit48'


def write(name,rows,create):
    buf=StringIO()
    out=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    data=buf.getvalue().encode('utf-8')
    path=ROOT/(name+'.csv')
    if create and not path.exists():
        with path.open('xb') as f:
            f.write(data)
    assert path.read_bytes().replace(b'\r\n',b'\n')==data,name
    print('B4517_TABLE',name,len(rows),sha256(data).hexdigest())


def contrasts(rows,deltas):
    out=[]
    for i,(r,t) in enumerate(zip(rows,order(),strict=True)):
        family,pop,unit,c,b=t
        assert r['candidate']==c and r['base']==b
        e,h=r['errors']
        assert deltas[i].sum()==h-e
        verdict='better' if r['passed'] else 'worse' if r['worse'] else 'unresolved'
        out.append(dict(test=i+1,family=family,cohort=pop,unit=unit,field=c[0],sensor=c[1],clock=c[2],
                        decoder=c[3],ref_field=b[0],ref_sensor=b[1],ref_clock=b[2],ref_decoder=b[3],
                        n=r['n'],errors=e,ref_errors=h,net=h-e,wins=r['wins'],losses=r['losses'],
                        ties=r['ties'],p=r['p'],gain_pp=r['gain_points'],lo_pp=r['ci_points'][0],
                        hi_pp=r['ci_points'][1],decision=verdict))
    return out


def retention(result):
    rows=[]
    for key in sorted(result['conditions']):
        for clock in 'NAB':
            a=result['conditions'][key]['all']['clocks'][clock]
            y=result['conditions'][key]['release']['clocks'][clock]['safety']
            rows.append(dict(condition=key,clock=clock,**y,all_identical=a['identical'],
                             all_opposite=a['opposite'],all_identical_tables=a['identical_tables'],
                             all_exactly_one=a['exactly_one'],all_min_different=a['min_different'],
                             all_max_different=a['max_different']))
    return rows


def orientation(d,key,hold,lens,chosen):
    """Profiles within an image pair and views are not independent samples."""
    law=key[:-3]
    field,state,_=key[-3:]
    markers=d['calibration_sign'][hold]
    ideal=np.ones((len(markers),3),int)
    if field=='X':
        ideal*=-1
    elif field=='H':
        ideal[np.arange(len(ideal)),lens[hold]]=-1
    policy=chosen[:,CLOCKS['L'].index(MAIN)]-1
    truth=int(law[0]=='D')
    out=[]
    for j,channel in enumerate(['lens0','lens1','common']):
        a=markers[:,:,:,j]
        b=a[np.arange(len(a)),policy]
        ok=(field!='G' and (field!='H' or j<2))
        expect=ideal[:,j,None]
        out.append(dict(law=law,field=field,state=state,channel=channel,profiles=b.size,
                        flips=int((a[:,0]!=a[:,1]).sum()),positive_at_selected=int((b>0).sum()),
                        wrong_given_motion=int((a[:,truth]!=expect).sum()) if ok else '',
                        wrong_given_choice=int((b!=expect).sum()) if ok else ''))
    return out


def decisions(result,hold,lens):
    dp=METHODS.index(DP)
    packet,signs,clocks={},[],[]
    for key in sorted(result['conditions']):
        arm=key[-1]
        law=key[:-3]
        effective=1 if law[0]=='F' else 2
        row=result['conditions'][key]['release']
        with np.load(ROOT/(key+'_potential.npz')) as f,np.load(ROOT/(key+'_labels.npz')) as y:
            a=f['choices'][hold]
            truth=y['truth'][hold]
            selected=np.column_stack([a,np.full(len(a),effective)])
            if arm=='L':
                signs+=orientation(f,key,hold,lens,selected)
                clocks.append(dict(condition=key[:-1]+'U',clock=FLAT,choices=len(a),
                                   missed=row['timing'][1],n='',correct_timing_errors='',
                                   double_errors='',errors='',flipped_errors='',expected_q05=''))
            mismatch=(f['policies'][hold,:,:,dp]!=truth[...,None])
            for i,tag in enumerate(CLOCKS[arm]):
                choice=selected[:,i]
                err=mismatch[np.arange(len(a)),choice]
                counts=err.sum(1)
                bad=choice!=effective
                assert (counts[bad]==1).all()
                same(counts.sum(0),row['errors'][i][dp])
                assert bad.sum()==len(a)-row['hits'][i]
                true,flipped=counts.sum(0)
                remainder=int(counts[~bad,0].sum())
                assert true==bad.sum()+remainder
                clocks.append(dict(condition=key,clock=tag,choices=len(a),missed=int(bad.sum()),
                              n=len(a)*2,correct_timing_errors=remainder,
                              double_errors=int((counts[:,0]==2).sum()),errors=int(true),
                              flipped_errors=int(flipped),expected_q05=f'{(19*true+flipped)/20:.2f}'))
                packet[key,tag]=(bad,err[:,:,0])
    return packet,signs,clocks


def switches(packet,result):
    rows,mechanism=[],[]
    for pop,laws in PAIRS.items():
        for f in TYPES:
            keys=[law+f+s for law in laws for s in STATES]
            def view(arm,tag):
                pairs=[packet[k+arm,tag] for k in keys]
                return [np.stack(q,1) for q in zip(*pairs,strict=True)]
            bad,err=view('L',MAIN)
            for arm,name in [('W',W),('L',CURRENT),('L',PLUG),('L',FISHER),('L',PAIRED),('L','oracle')]:
                miss,base=view(arm,name)
                gained=~err&base
                harmed=err&~base
                assert gained.sum()-harmed.sum()==base.sum()-err.sum()
                rows.append(dict(cohort=pop,field=f,reference=name,ref_sensor=arm,groups=len(bad),
                                 opportunities=bad.size,identities=err.size,ref_missed=int(miss.sum()),
                                 missed=int(bad.sum()),ref_errors=int(base.sum()),errors=int(err.sum()),
                                 rescues=int(gained.sum()),harm=int(harmed.sum()),
                                 rescued_groups=int(gained.any((1,2)).sum()),
                                 harmed_groups=int(harmed.any((1,2)).sum()),
                                 net=int(base.sum()-err.sum())))
            diag=np.array([result['corners'][k]['release'] for k in keys]).sum(0)
            assert diag[0]==view('W',W)[1].sum() and diag[3]==err.sum()
            effective=view('L','oracle')[1].sum(2)
            for arm,name in [('W',W),('L',MAIN),('L',CURRENT),('L',PLUG),('L',FISHER),('L',PAIRED)]:
                wrong,answers=view(arm,name)
                if arm=='L':
                    same(answers.sum(2),np.where(wrong,1,effective))
                on_target=answers.sum(2)[~wrong]
                outcome=np.bincount(on_target,minlength=3)
                assert outcome.sum()+wrong.sum()==wrong.size
                assert wrong.sum()+outcome[1]+2*outcome[2]==answers.sum()
                mechanism.append(dict(cohort=pop,field=f,sensor=arm,clock=name,opportunities=wrong.size,
                                 identities=answers.size,missed=int(wrong.sum()),
                                 effective_0=int(outcome[0]),effective_1=int(outcome[1]),
                                 effective_2=int(outcome[2]),errors=int(answers.sum()),
                                 decodedW_clockW=diag[0],decodedW_clockL=diag[1],
                                 decodedL_clockW=diag[2],decodedL_clockL=diag[3]))
    return rows,mechanism


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Enable assertions, optionally use --write')
    create=bool(sys.argv[1:])
    result=checked(ROOT/'results.json',SCORE)
    assert result['bound']==BOUND
    with np.load(ROOT/'design.npz') as f:
        hold,lens=f['keep'],f['lens']
    ids,deltas=run()
    assert deltas.shape==(272,864)
    path=ROOT/'paired.npz'
    inputs=dict(seed=ids,baseline_minus_candidate=deltas)
    if create and not path.exists():
        with path.open('xb') as f:
            np.savez_compressed(f,**inputs)
    with np.load(path) as f:
        assert set(f)==set(inputs)
        for key,val in inputs.items():
            same(f[key],val)
    packet,signs,clocks=decisions(result,hold,lens)
    changes,effects=switches(packet,result)
    tables=[('contrasts',contrasts(result['tests'],deltas),272),('retention',retention(result),192),
            ('timing',clocks,1024),('directions',signs,96),('changes',changes,48),('effects',effects,48)]
    for name,rows,n in tables:
        assert len(rows)==n
        write(name,rows,create)
    print('B4517_VERDICTS',dict(Counter(t['decision'] for t in tables[0][1])))


if __name__=='__main__':
    main()
