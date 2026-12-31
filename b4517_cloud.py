"""B45.17. Portable cross-system score fingerprints, separate from acquisition and prediction.

Use from the checkout root. The independent review is in b4517_review.py.
No labels are needed for 'inputs'. 'summary' only reads final outputs.
"""
from hashlib import sha256
from pathlib import Path
import sys, json
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'reference'
BOUND='a6095289ce4ba93765620ac38c49fea2024c454780f44c1f62129bdaaae4d13b'
MAIN='memory_logit48'
DP='one_guard_dp'


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def inputs():
    assert sha(ROOT/'bound.json')==BOUND
    ledger=json.loads((ROOT/'bound.json').read_bytes())
    assert len(ledger['sha256'])==164 and len(ledger['conditions'])==64
    for file,expected in ledger['sha256'].items():
        assert sha(ROOT/file)==expected,file
    assert len(ledger['methods'])==111 and DP in ledger['methods']
    with np.load(ROOT/'design.npz') as f:
        assert len(np.unique(f['seed']))==960 and (f['keep'].reshape(48,20).sum(1)==18).all()
    return ledger


def canonical(record):
    """Recursively sort object keys, preserving integers and exact probability strings."""
    return json.dumps(record,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':')).encode()


def nonfloating(obj):
    if isinstance(obj,dict):
        return {k:nonfloating(v) for k,v in obj.items() if not isinstance(v,float)}
    if isinstance(obj,list):
        return [nonfloating(v) for v in obj if not isinstance(v,float)]
    return obj


def summary():
    ledger=inputs()
    result=json.loads((ROOT/'results.json').read_bytes())
    assert result['bound']==BOUND
    assert len(result['conditions'])==64 and set(result['conditions'])==set(ledger['conditions'])
    assert result['controllers']==ledger['clocks'] and result['methods']==ledger['methods']
    assert len(result['tests'])==272 and len(result['labels'])==64
    content,discrete=sha256(),sha256()
    for tag in sorted(ledger['conditions']):
        path=ROOT/(tag+'_labels.npz')
        assert sha(path)==result['labels'][path.name]
        with np.load(path,allow_pickle=False) as f:
            for k in sorted(f.files):
                x=f[k]
                assert len(x)==960 and x.dtype.kind in 'ibuf' and np.isfinite(x).all()
                z=x.astype(x.dtype.newbyteorder('<'),copy=False)
                for stream in ([content,discrete] if x.dtype.kind!='f' else [content]):
                    stream.update(canonical([tag,k,z.shape,z.dtype.str]))
                    stream.update(z.tobytes())
    # NPZ zip packaging and JSON member order are not mathematical results.
    body={k:v for k,v in result.items() if k!='labels'}
    verdicts=[sum(t[k] for t in result['tests']) for k in ['passed','worse']]
    print('B4517_FINGERPRINT',json.dumps(dict(bound=BOUND,score=sha(ROOT/'results.json'),
          numeric_arrays=content.hexdigest(),discrete_arrays=discrete.hexdigest(),
          full_tables=sha256(canonical(body)).hexdigest(),
          discrete_tables=sha256(canonical(nonfloating(body))).hexdigest(),
          decisions=[*verdicts,272-sum(verdicts)],flags=result['flags']),sort_keys=True))
    dp=result['methods'].index(DP)
    for pop,laws in [('regular',['F','D']),('degraded',['FT','DT'])]:
        for field in 'GTXH':
            counts={}
            for a,clock in [('L',MAIN),('L','current_logit48'),('L','plug_logit48'),
                            ('L','memory_fisher48'),('L','paired_logit48'),('W','balance_between16')]:
                idx=result['controllers'][a].index(clock)
                z=[result['conditions'][law+field+s+a]['release'] for law in laws for s in 'CJ']
                counts[clock]=[3456-sum(c['hits'][idx] for c in z),sum(c['errors'][idx][dp][0] for c in z)]
            print('B4517_CELL',pop,field,json.dumps(counts,sort_keys=True))
    return result


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['inputs'],['summary']):
        raise RuntimeError('Use inputs or summary with assertions enabled')
    if sys.argv[1]=='inputs':
        print('B4517_INPUTS',len(inputs()['sha256']),BOUND)
    else:
        summary()
