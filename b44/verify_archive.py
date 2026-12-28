"""Read-only audit using just NumPy and Python. Never imports a trainer, model or simulator."""
from pathlib import Path
import argparse
import json
import numpy as np
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
TRIALS = [
    ('B44.1','','b44','all',36,80),
    ('B44.2','joint','joint','unseen',0,96),
    ('B44.3','check','capped','unseen',0,96),
    ('B44.4','mixture','gate','unseen',0,96),
    ('B44.5','history','memory','unseen',0,128),
    ('B44-DP','axis','axis','new',0,96)]
SIDES = [('axis','switched'),('history','switch16'),('history','switch1')]


def check_counts(data,doc,mask,truth,ok,main):
    n = len(truth)
    rows = doc.get('metrics',doc.get('results'))
    assert int(mask.sum())*4==doc['trials']
    correct = data[main][:n][mask]==truth[mask,None]
    for k,expected in rows.items():
        x = data[k][:n][mask]
        y = truth[mask,None]
        assert x.shape==correct.shape
        assert ((x>=-1)&(x<6)).all()
        np.testing.assert_array_equal(x<0,~ok[mask],err_msg=k)
        wrong = x!=y
        rescue = int((wrong&correct).sum())
        harm = int((~wrong&~correct).sum())
        for field,value in [('errors',wrong.sum()),('persistent',wrong.all(1).sum()),
                            ('first',wrong[:,0].sum()),('rescue',rescue),('harm',harm),
                            ('rescued',rescue),('harmed',harm)]:
            if field in expected:
                assert int(value)==expected[field],(k,field,value,expected[field])
        if 'saved' in expected:
            assert rescue-harm==expected['saved'][0],k
    return dict(methods=len(rows),main=main,decisions=int(correct.size),
                errors=int((~correct).sum()),persistent=int((~correct).all(1).sum()),
                released=int(mask.sum()),missing=int((~ok[mask]).sum()))


def inspect_trial(name,directory,main,tag,start,n,previous,out):
    folder = ROOT/directory
    docs = json.loads((folder/'results.json').read_text(encoding='utf-8'))
    with np.load(folder/'design.npz',allow_pickle=False) as f:
        seeds,release = f['seed'],f['common']
    assert seeds.shape==release.shape and seeds.shape[1]==80
    assert (release.sum(1)==72).all() and np.unique(seeds).size==seeds.size
    assert not np.intersect1d(previous,seeds).size
    assert len(list(folder.glob('run[0-9][0-9][0-9].npz')))==len(seeds)
    if (folder/'splits.npz').exists():
        with np.load(folder/'splits.npz',allow_pickle=False) as f:
            for k in f.files:
                assert not np.intersect1d(f[k],seeds).size
    values = []
    for j in range(len(seeds)):
        with np.load(folder/f'run{j:03d}.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(seeds[j],f['seed'])
            np.testing.assert_array_equal(release[j],f['common'])
            img = f['frames']
            assert img.shape==(80,15,2,120,160) and img.dtype==np.uint8
            valid = np.isfinite(f['restored']).all((2,3))
            assert valid.shape==(80,15)
            values.append((f['truth'],valid[:,:11].all(1,keepdims=True)&valid[:,11:]))
    y,valid = map(np.stack,zip(*values))
    filename = 'stable.npz' if directory in ['history','axis'] else 'policy.npz'
    with np.load(folder/filename,allow_pickle=False) as policy:
        for k,value in [('seed',seeds),('common',release),('truth',y),('ok',valid)]:
            np.testing.assert_array_equal(value[start:],policy[k],err_msg=name+' '+k)
        selected = slice(start,start+n)
        report = check_counts(policy,docs[tag],release[selected],y[selected],valid[selected],main)
        report['shards'] = len(seeds)
        out[name] = report
        if directory=='axis':
            out['axis_repeat'] = check_counts({k:policy[k][n:] for k in docs['repeat']['metrics']},
                                             docs['repeat'],release[n:],y[n:],valid[n:],main)
        for root,side in SIDES:
            if root!=directory:
                continue
            with np.load(folder/(side+'.npz'),allow_pickle=False) as q:
                for k in ('seed','common','truth','ok','anisodp','dp','fitted','prior_pool'):
                    np.testing.assert_array_equal(q[k],policy[k][:n],err_msg=side+' '+k)
                out[side] = check_counts(q,docs[side],release[:n],y[:n],valid[:n],main)
    print(name,report,flush=True)
    return np.r_[previous,seeds.ravel()]


def audit():
    seeds = np.array([],dtype='int64')
    out = {}
    for entry in TRIALS:
        seeds = inspect_trial(*entry,seeds,out)
    out['unique_source_jobs'] = int(len(seeds))
    out['source_frame_count'] = int(len(seeds)*15*2)
    out['released_new_jobs'] = sum(out[k[0]]['released'] for k in TRIALS)
    # No combined error rate: every main model and motion generator differs.
    return out


def manifest():
    files = sorted([p for p in ROOT.rglob('*') if p.is_file() and p.suffix in
                    ('.npz','.pt','.zip')],key=lambda p:p.relative_to(ROOT).as_posix())
    rows = []
    for p in files:
        with p.open('rb') as f:
            h = sha256()
            for block in iter(lambda:f.read(1024*1024),b''):
                h.update(block)
        rows.append(h.hexdigest()+'  '+p.relative_to(ROOT).as_posix())
    return '\n'.join(rows)+'\n'


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true',help='Regenerate the audit summary and binary manifest')
    parser.add_argument('--counts-only',action='store_true',help='Skip checksums e.g. for regenerated weights')
    args = parser.parse_args()
    summary = audit()
    dest = ROOT/'archive.json'
    checksums = ROOT/'SHA256SUMS'
    if args.record:
        dest.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        checksums.write_text(manifest(),encoding='utf-8')
    else:
        assert json.loads(dest.read_text(encoding='utf-8'))==summary
        if not args.counts_only:
            assert checksums.read_text(encoding='utf-8')==manifest()
    print('OK',summary['unique_source_jobs'],summary['released_new_jobs'])
