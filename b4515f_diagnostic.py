"""Post-score breakdown only. No fitting or policy selection."""
import csv
import io
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'speed'
EXPECTED='32436bd3f263a02e21e917df42120abb85ef04727bdf29120ca5d13552df850b'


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
    assert len(rows)==1+54*63
    persist(ROOT/'errors.csv',rows)


def analyze(scores):
    table=[['family','released','seed','fault_time_index','turn_center','turn_half_width','wrong_masks',
            'first_wrong_mask','truth','advice','physical_true_paths','feasible_continue','feasible_reverse',
            'feasible_after','pair_honest','local_honest','pair_inverted','local_inverted','skipped_actual_fault']]
    view=[['family','cohort','reversals','total','ambiguous','prefix_motion','safe','supported_true_exit',
           'supported_other_exit','support_both','advice','wrong','continue_only_wrong','reverse_only_wrong',
           'both_laws_wrong','no_rotation_fault_wrong','rotation_skipped_wrong','other_skipped_wrong',
           'after_only','either_only','different_advice','different_pair_decisions','different_local_decisions']]
    methods=scores['methods']
    for law in 'TQRJLBUSX':
        with np.load(ROOT/f'{law}_potential.npz') as f,np.load(ROOT/f'{law}_labels.npz') as y:
            data={**dict(f),**dict(y)}
        with np.load(ROOT/'design.npz') as f:
            codes=f[law+'_patterns']
        parameters=[]
        for j in range(8):
            with np.load(ROOT/'bank'/f'{law}_{j:02d}.npz') as f:
                parameters.append(f['parameters'])
        params=np.concatenate(parameters)
        a=data['advice']
        union=a[...,2]
        after=a[...,3]
        y=data['truth']
        path=data['support']
        left=path&1!=0
        right=path&2!=0
        valid=left|right
        matched=y[...,None]==np.arange(24)%2
        true=(valid & matched).any(-1)
        other=(valid & ~matched).any(-1)
        use=union>=0
        ambiguous=data['mask']==3
        np.testing.assert_array_equal(use,(true^other)&ambiguous)
        wrong=use&(union!=y)
        assert not (wrong & true).any()
        h=left.any(-1)
        r=right.any(-1)
        fault=data['fault']
        omit=(fault[...,None]==np.arange(24)//8+1)
        skipped=(valid&omit).any(-1)
        pred=data['decisions']
        def different(parent):
            x,z=[methods.index(k+'_'+parent) for k in ('either','after')]
            return (pred[...,x,:]!=pred[...,z,:]).any(-1)
        cnt=np.array([int(q).bit_count() for q in codes])
        for cohort,take in [('all',np.ones(640,bool)),('release',data['keep'])]:
            record=scores['scores'][law][cohort]
            assert int(wrong[take].any((1,2)).sum())==record['bad_advice']['either']['groups']
            for j in np.unique(cnt):
                mask=np.broadcast_to(take[:,None,None]&(cnt[None,:,None]==j),wrong.shape)
                stats=[int(x[mask].sum()) for x in [
                    ambiguous,data['moving'],data['safe'],true,other,true&other,use,wrong,
                    wrong&h&~r,wrong&r&~h,wrong&h&r,wrong&(fault==0),wrong&skipped,
                    wrong&~skipped&(fault!=0),(after>=0)&~use,(after<0)&use,
                    (after>=0)&use&(after!=union),different('pair'),different('local')]]
                s=record['flips'][str(j)]
                assert mask.sum()==s['mass'] and stats[6]==s['advice']['either']['issued']
                assert stats[7]==s['advice']['either']['incorrect']==sum(stats[8:11])==sum(stats[11:14])
                view.append([law,cohort,int(j),int(mask.sum()),*stats])
        def indices(flags):
            return ' '.join(map(str,np.flatnonzero(flags))) or 'none'
        for i in np.flatnonzero(wrong.any((1,2))):
            j,w=np.argwhere(wrong[i])[0]
            key=(i,j,w)
            branches=[pred[key][methods.index(p),s] for s in (0,1) for p in ('pair','local')]
            row=[law,int(data['keep'][i]),data['seed'][i],fault[key],*params[i,5:7],
                 int(wrong[i].sum()),codes[j],y[key],union[key],indices(data['true_paths'][key]),
                 indices(left[key]),indices(right[key]),indices((path[key]&4)>0),
                 *branches,int(skipped[key])]
            assert len(row)==len(table[0])
            table.append(row)
    assert all(len(row)==len(view[0]) for row in view)
    persist(ROOT/'support.csv',view)
    persist(ROOT/'counterexamples.csv',table)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    content=(ROOT/'results.json').read_bytes()
    assert sha256(content).hexdigest()==EXPECTED
    r=json.loads(content)
    errors(r)
    analyze(r)


if __name__=='__main__':
    main()
