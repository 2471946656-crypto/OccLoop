"""Trace version-specific resampling without rerunning any image or label pipeline.

Match all non-interval entries exactly. Require the complete canonical digest
from one of the two preserved first scores. Report every endpoint discrepancy.
"""
import csv,json,sys
from hashlib import sha256
import numpy as np
from b4517_exact import inputs,verdict
from b4517_cloud import ROOT,canonical,nonfloating
from b4517_tables import write


def regenerate(report,deltas):
    rows=[]
    for j,(item,data) in enumerate(zip(report['tests'],deltas,strict=True)):
        v,n=np.unique(data,return_counts=True)
        rng=np.random.default_rng([451713,j])
        values=rng.multinomial(864,n/864,size=20000)@v
        u=item['n']//864
        low,high=np.percentile((100/u)*values/864,[2.5,97.5]).tolist()
        record=verdict(int(data.sum()),item['wins'],item['losses'],low,high)
        assert (record=='better',record=='worse')==(item['passed'],item['worse'])
        assert abs(values).max()<=u*864
        rows.append(dict(test=j+1,totals_sha256=sha256(values.astype('<i2').tobytes()).hexdigest(),
                         sorted_sha256=sha256(np.sort(values).astype('<i2').tobytes()).hexdigest(),
                         low_pp=low,high_pp=high))
        item['ci_points']=[low,high]
    return rows


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Use assertions and optionally --write')
    report,data=inputs()
    report.pop('labels')
    record=json.loads((ROOT/'cross-platform.json').read_bytes())
    original=[row['ci_points'][:] for row in report['tests']]
    generated=regenerate(report,data)
    table_digest=sha256(canonical(report)).hexdigest()
    discrete=sha256(canonical(nonfloating(report))).hexdigest()
    assert discrete==record['windows']['discrete_tables']==record['linux']['discrete_tables']
    where,=[k for k in ('windows','linux') if record[k]['full_tables']==table_digest]
    if sys.argv[1:]:
        if where!='windows' or np.__version__!='2.5.5':
            raise ValueError('Only the original reference version may produce this trace')
        write('resampling',generated,True)
    with (ROOT/'resampling.csv').open(encoding='utf-8',newline='') as f:
        reference=list(csv.DictReader(f))
    changed,sorted_changed,shifts=[],[],[]
    for x,y,ci in zip(generated,reference,original,strict=True):
        idx=x['test']
        assert idx==int(y['test'])
        if x['totals_sha256']!=y['totals_sha256']:
            changed.append(idx)
        if x['sorted_sha256']!=y['sorted_sha256']:
            sorted_changed.append(idx)
        for k,v in zip(('low_pp','high_pp'),ci,strict=True):
            assert float(y[k])==v
            if x[k]!=v:
                shifts.append([idx,k,v,x[k]])
    if where=='windows' and np.__version__=='2.5.5':
        assert not changed and not sorted_changed and not shifts
    if where=='linux':
        assert len(shifts)==10
    print('B4517_RESAMPLING',json.dumps(dict(version=np.__version__,original_table=where,
          digest=table_digest,changed_sequences=len(changed),changed_histograms=len(sorted_changed),
          affected_histograms=sum(i in sorted_changed for i,k,v,x in shifts),
          changed_endpoints=shifts,changed_verdicts=0),sort_keys=True))


if __name__=='__main__':
    main()
