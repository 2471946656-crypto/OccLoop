"""Post-score breakdown only. No fitting or policy selection."""
import csv
import io
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'turncount'
EXPECTED='b003c268e31b4da413272a1a9545d9c0f5c34add3f1026baf163f771e0a6c7ae'


def persist(path,rows):
    buf=io.StringIO(newline='')
    w=csv.writer(buf,lineterminator='\n')
    w.writerows(rows)
    data=buf.getvalue().encode('utf-8')
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
    print(path.name,len(rows)-1)


def errors(r):
    rows=[['family','cohort','actual_reversals','units','policy','truthful_error_units','inverted_error_units',
           'fixed_20','harmed_20']+['error_pct_at_'+str(i) for i in r['q_percent']]]
    def output(k,t,j,z):
        for name in r['methods']:
            h=z['methods'][name]
            row=[k,t,j,z['mass'],name,h['honest'],h['inverted'],h.get('fixed20',''),h.get('harmed20','')]
            rows.append(row+['%.9f'%v for v in h['percent']])
    for k,d in r['scores'].items():
        for t,p in d.items():
            for j,z in p['flips'].items():
                output(k,t,j,z)
    for label,z in r['endpoints'].items():
        k,t=label.split('_')
        output(k,t,'balanced',z)
    assert len(rows)==1+60*111
    persist(ROOT/'errors.csv',rows)


def evidence(r):
    methods=r['methods']
    labels=['zero','one','two','free','post','agree','either']
    details=[['family','cohort','reversals','arm','packets','ambiguous','advice','wrong','right_groups',
              'wrong_groups','pair_fixed20','pair_harmed20','local_fixed20','local_harmed20',
              'new_vs_free','new_vs_post','new_vs_two']]
    witnesses=[['family','seed','released','slot','packets','originally_two','either_issued','either_wrong',
                'one_issued','one_wrong','two_issued','two_wrong','free_issued','free_wrong',
                'one_no_supported_true','one_no_support','one_wrong_parent_correct','one_correct_parent_wrong',
                'one_lost_all_true_but_abstained','one_wrong_mask','one_first_bad_exit','one_true_exit',
                'one_wrong_paths']]
    for name in 'TQRJLBUSXW':
        with np.load(ROOT/(name+'_potential.npz')) as f,np.load(ROOT/(name+'_labels.npz')) as y:
            v={**dict(f),**dict(y)}
        with np.load(ROOT/'design.npz') as f:
            codes=f[name+'_patterns']
            slots=f[name+'_slot']
        flips=np.array([int(c).bit_count() for c in codes])
        pred=v['decisions']
        advice=np.concatenate([v['replies'],v['advice'][...,2:3]],axis=-1)
        issued=advice>=0
        y=v['truth']
        bad=issued&(advice!=y[...,None])
        same=(advice==y[...,None])
        ambiguous=v['mask']==3
        valid=(v['angular']&2)!=0
        missed=~(v['true_paths']&valid).any(-1)&v['safe']
        none=~valid.any(-1)&v['safe']
        assert not (issued & ~ambiguous[...,None]).any()
        assert not (bad[...,1]&~missed).any()
        for cohort,take in [('all',np.ones(len(y),bool)),('release',v['keep'])]:
            summary=r['scores'][name][cohort]
            stats=summary['support']['one']
            assert stats['no_true_path']==missed[take].sum() and stats['neither']==none[take].sum()
            for k in np.unique(flips):
                use=np.broadcast_to(take[:,None,None]&(flips==k)[None,:,None],y.shape)
                for j,arm in enumerate(labels):
                    requested=issued[...,j]&use
                    wrong=bad[...,j]&use
                    row=[name,cohort,k,arm,int(use.sum()),int((use&ambiguous).sum()),int(requested.sum()),
                         int(wrong.sum()),int((requested&~wrong).any((1,2)).sum()),int(wrong.any((1,2)).sum())]
                    for parent in ['pair','local']:
                        old=pred[...,methods.index(parent),:][use]!=y[use][:,None]
                        cur=pred[...,methods.index(arm+'_'+parent),:][use]!=y[use][:,None]
                        fix=int(((old&~cur)*[19,1]).sum())
                        harm=int(((~old&cur)*[19,1]).sum())
                        scores=summary['flips'][str(k)]['methods']
                        assert fix-harm==scores[parent]['units20']-scores[arm+'_'+parent]['units20']
                        assert np.array_equal((old!=cur).any(-1)&~requested[use],np.zeros(len(old),bool))
                        row.extend([fix,harm])
                    for z in [3,4,2]:
                        row.append(int((requested&~issued[...,z]).sum()))
                    details.append(row)
        original=pred[...,methods.index('pair'),:]
        parent_correct=(original==y[...,None]).any(-1)
        parent_wrong=(original!=y[...,None]).any(-1)
        for i in range(len(y)):
            line=[name,int(v['seed'][i]),int(v['keep'][i]),int(slots[i]),int(y[i].size),int(ambiguous[i].sum())]
            for col in [6,1,2,3]:
                line.extend([int(issued[i,...,col].sum()),int(bad[i,...,col].sum())])
            line.extend([int(missed[i].sum()),int(none[i].sum()),int((bad[i,...,1]&parent_correct[i]).sum()),
                         int((same[i,...,1]&parent_wrong[i]).sum()),int((missed[i]&~issued[i,...,1]).sum())])
            if bad[i,...,1].any():
                j,h=np.argwhere(bad[i,...,1])[0]
                line.extend([int(codes[j]),int(advice[i,j,h,1]),int(y[i,j,h]),
                             ' '.join(map(str,np.flatnonzero(valid[i,j,h])))])
            else:
                line.extend(['']*4)
            witnesses.append(line)
    assert len(details)==365 and len(witnesses)==6401
    for file,rows in [('evidence.csv',details),('groups.csv',witnesses)]:
        assert all(len(row)==len(rows[0]) for row in rows)
        persist(ROOT/file,rows)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    content=(ROOT/'results.json').read_bytes()
    assert sha256(content).hexdigest()==EXPECTED
    r=json.loads(content)
    errors(r)
    evidence(r)


if __name__=='__main__':
    main()
