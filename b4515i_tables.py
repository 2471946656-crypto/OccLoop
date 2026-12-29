"""Post-score public tables. Keep scheduling mistakes separate from identity mistakes."""
import io
import csv
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from b4515i_calcheck import model,values,close

ROOT=Path(__file__).resolve().parent/'b45'/'onset'
SCORE='65410d924578c754cf7e83e61a22e167d2cbf311626961bdcf327593b9f18538'


def write(file,rows):
    buf=io.StringIO(newline='')
    assert all(len(row)==len(rows[0]) for row in rows)
    csv.writer(buf,lineterminator='\n').writerows(rows)
    path=ROOT/file
    data=buf.getvalue().encode('utf-8')
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print(file,len(rows)-1)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    content=(ROOT/'results.json').read_bytes()
    assert sha256(content).hexdigest()==SCORE
    r=json.loads(content)
    methods,clocks=r['methods'],r['controllers']
    table=[['cohort','population','clock','method','packets','accurate_errors','inverted_errors',
            'percent_accurate','percent_q5','min_accurate_per_group']]
    for label,pop in r['scores'].items():
        for k,record in pop.items():
            n=record['packets']
            for i,c in enumerate(clocks):
                for j,m in enumerate(methods):
                    if m not in ('pair','local','guard_dp','dp32','one_guard_dp','one_pair','one_blind'):
                        continue
                    u,v=record['errors'][i][j]
                    table.append([label,k,c,m,n,u,v,'%.9f'%(100*u/n),'%.9f'%((95*u+5*v)/n),
                                  record['min_per_group'][i][j][0]])
    with np.load(ROOT/'design.npz') as f:
        ids,keep=f['seed'],f['keep']
    ext=json.loads((ROOT/'extension.json').read_bytes())
    assert ext['source']==SCORE
    contrasts=[['index','stage','cohort','clock','method','ref_clock','ref_method','units','candidate_errors',
                'base_errors','gain_pp','lower_pp','upper_pp','wins','losses','ties','p','stage_verdict','joint_verdict']]
    for j,(row,outcome) in enumerate(zip(r['tests']+ext['secondary'],ext['joint'])):
        word='lower' if row['passed'] else 'higher' if row['worse'] else 'unresolved'
        contrasts.append([j+1,'primary' if j<24 else 'secondary',row['cohort'],*row['candidate'],*row['base'],
                          row['n'],*row['errors'],row['gain_points'],*row['ci_points'],row['wins'],
                          row['losses'],row['ties'],row['p'],word,outcome])
    diagnostic=[['cohort','population','score','groups','late_ranked_above_early','rank_ties',
                 'both_correct','only_early_correct','only_late_correct','both_wrong','missed_of_2n',
                 'flat_missed','sign_reversed_missed','mean_margin','sd_pair_midpoint','mean_cut_offset']]
    timing=[['cohort','population','clock','groups','opportunities','informative','missed','flat_missed',
             'sign_reversed_missed','dp_wrong_unresolved','dp_wrong_resolved','one_pair_wrong_unresolved',
             'one_pair_wrong_resolved']]
    show=['learned','absbest','abs_fit','aligned_fit','aligned_clip','position','fisher','point','paired']
    groups=[['seed','condition','released','informative_clock','entry_angular_rate','prefix_trend','phase_residual']+
            [c+'_'+z for c in show for z in ['time','flat_time','reversed_time','dp_errors','one_pair_errors']]]
    fit=model()
    with np.load(ROOT/'development.npz') as f:
        features=f['x']
    scores={'dev0':values(features[0],fit),'dev1':values(features[1],fit)}
    means={}
    dp=methods.index('one_guard_dp')
    one=methods.index('one_pair')
    for k in ['E','F','D','Z','FT','DT']:
        good=1 if k in ('E','F','FT') else 2
        with np.load(ROOT/(k+'_potential.npz')) as d,np.load(ROOT/(k+'_labels.npz')) as y:
            c=np.column_stack([d['choices'],np.full(720,good)])
            flat=d['symmetric']
            flip=d['inverted']
            x=d['features']
            scores[k]=values(x,fit)
            errors=(d['policies'][:,:,:,[dp,one],0]!=y['truth'][...,None]).sum(2)
            selected=errors[np.arange(len(x))[:,None],c]
            assert (selected[c!=good]==1).all()
            means[k]=(c!=good,flat!=good,flip!=good,selected)
            for i in range(len(ids)):
                line=[int(ids[i]),k,int(keep[i]),'NAB'[good],x[i,0],x[i,11],x[i,12]]
                for name in show:
                    j=clocks.index(name)
                    line.extend(['NAB'[c[i,j]],'NAB'[flat[i,j]],'NAB'[flip[i,j]],*selected[i,j].tolist()])
                groups.append(line)
    scopes={'ED':['E','D'],'FD':['F','D'],'T':['FT','DT'],'EZ':['E','Z']}
    scopes.update({k:[k] for k in means})
    for stage,take in [('all',np.ones(len(ids),bool)),('release',keep)]:
        for pop,keys in scopes.items():
            a,b,f,s=[sum(means[k][j][take].sum(0) for k in keys) for j in range(4)]
            n=int(take.sum())
            for j,c in enumerate(clocks):
                ref=r['scores'][stage][pop]['errors'][j]
                same_dp=ref[dp][0]
                same_one=ref[one][0]
                assert same_dp==s[j,0] and same_one==s[j,1]
                timing.append([stage,pop,c,n,n*len(keys),n*len(keys)-a[j],a[j],
                               '' if c=='oracle' else b[j],'' if c=='oracle' else f[j],
                               a[j],same_dp-a[j],a[j],same_one-a[j]])
    for stage,take in [('development',np.ones(320,bool)),('all',np.ones(len(ids),bool)),('release',keep)]:
        source={'ED':['dev0','dev1']} if stage=='development' else scopes
        for pop,keys in source.items():
            if len(keys)!=2:
                continue
            early,late=keys
            for tag,entry in fit['thresholds'].items():
                x=scores[early][tag][take]
                y=scores[late][tag][take]
                t=entry['cut']
                a,b=x<t,y>=t
                n=int(take.sum())
                errors=int((~a).sum()+(~b).sum())
                if stage=='development':
                    assert errors==entry['errors']
                    flat=flip=''
                else:
                    j=clocks.index(tag)
                    flat,flip=[sum(int(means[k][idx][take,j].sum()) for k in keys) for idx in (1,2)]
                    assert errors==sum(int(means[k][0][take,j].sum()) for k in keys)
                    if pop=='EZ':
                        close(x,y)
                        assert errors==n
                diff=y-x
                mid=(x+y)/2
                diagnostic.append([stage,pop,tag,n,int((x<y).sum()),int((x==y).sum()),int((a&b).sum()),
                                   int((a&~b).sum()),int((~a&b).sum()),int((~a&~b).sum()),errors,flat,flip,
                                   float(diff.mean()),float(mid.std()),float((mid-t).mean())])
    write('decoders.csv',table)
    write('timing.csv',timing)
    write('groups.csv',groups)
    write('matched.csv',diagnostic)
    write('contrasts.csv',contrasts)


if __name__=='__main__':
    main()
