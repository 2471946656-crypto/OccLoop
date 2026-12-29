"""Post-score public tables. Keep scheduling mistakes separate from identity mistakes."""
import io
import csv
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'sampling'
SCORE='bb2af8b0f3432000ced755d709574a2ee84117151fa89cb395ddd41adb1ea6cd'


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
                    u,v=record['errors'][i][j]
                    table.append([label,k,c,m,n,u,v,'%.9f'%(100*u/n),'%.9f'%((95*u+5*v)/n),
                                  record['min_per_group'][i][j][0]])
    with np.load(ROOT/'design.npz') as f:
        ids,keep=f['seed'],f['keep']
    group=[['seed','condition','released','learned_rate','selected','informative','different_pixels',
            'pair_wrong','local_wrong','guard_dp_wrong','one_guard_dp_wrong','one_pair_wrong','one_blind_wrong',
            'status_address_world0','status_address_world1']]
    sched=[['cohort','condition','scheduler','method','groups','early','late','nominal','informative',
            'unresolved_groups','errors_unresolved','errors_informative','extra_over_clock_oracle']]
    fields=['pair','local','guard_dp','one_guard_dp','one_pair','one_blind']
    for name in 'EDZ':
        with np.load(ROOT/(name+'_potential.npz')) as f,np.load(ROOT/(name+'_labels.npz')) as y:
            d={k:f[k] for k in ['speeds','address','choices','policies']}
            truth=y['truth']
            pixels=y['different_pixels']
        correct=1 if name=='E' else 2
        errors=(d['policies'][...,0]!=truth[...,None]).sum(2)
        i=np.arange(len(ids))
        pick=d['choices'][:,0,0]
        idx=[methods.index(f) for f in fields]
        for j,c in enumerate(pick):
            group.append([int(ids[j]),name,int(keep[j]),float(d['speeds'][j,0,0]),'NAB'[c],int(c==correct),
                          int(pixels[j,8+c]) if c else 0,*errors[j,c,idx].tolist(),
                          *d['address'][j,c].tolist()])
        for mode,take in [('all',np.ones(len(ids),bool)),('release',keep)]:
            for c,tag in enumerate(clocks):
                x=d['choices'][:,0,c] if tag!='oracle' else np.full(len(ids),correct)
                matched=take&(x==correct)
                hidden=take&~matched
                for j in idx:
                    draw=errors[i,x,j]
                    obs=int(draw[matched].sum())
                    impossible=int(draw[hidden].sum())
                    amount=r['scores'][mode][name]['errors'][c][j][0]
                    assert impossible==hidden.sum() and impossible+obs==amount
                    assert int(matched.sum())==r['conditions'][name][mode]['hits'][c]
                    spread=amount-int(errors[take,correct,j].sum())
                    sched.append([mode,name,tag,methods[j],int(take.sum()),int((x[take]==1).sum()),
                                  int((x[take]==2).sum()),int((x[take]==0).sum()),int(matched.sum()),
                                  int(hidden.sum()),impossible,obs,spread])
    write('errors.csv',table)
    write('scheduling.csv',sched)
    write('groups.csv',group)


if __name__=='__main__':
    main()
