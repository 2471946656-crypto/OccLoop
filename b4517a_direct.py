"""B45.17a direct inference audit, no resetting intermediate values from saved outputs.

Run export in the public checkout, infer in a new camera-only working tree,
then compare back in the checkout. No generation of new study examples.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from b4517a_core import (REPO,ROOT,BLOCKS,LAWS,SIZE,CODES,api,setup,bound,
                         path,load,digest,save,same)

LOCK='f0918ef89f8e52d4b3f277eee24db71fabd1e041d6c45ff1a05ccbbae1093a10'
CAMERA=('hom','polarity','width','white','entry','counts','index','pixels')
WEIGHTS=('b45/value/model.json','b45/gain/model.json','b45/arrow/model.json','b45/arrow/ties.json')
STANDALONE='b45/reference/recover.py'
NUMERIC=('margin','reading','center','moments','gain','prefix_range')
DISCRETE=('clock','address','signs','potential','routes','mask','cuts','available',
          'choice','accept','table','support','moving','safe','advice','strategies',
          'angular','replies','policies')
assert len(DISCRETE)==19 and len(NUMERIC)==6


def weights():
    a,b,c,d=[json.loads((REPO/k).read_bytes()) for k in WEIGHTS]
    return a,b,(c,d)


def source_files():
    # Only root-level code imported by the public producer and this driver.
    import b4517a_capture
    chosen=set()
    for module in list(sys.modules.values()):
        item=getattr(module,'__file__',None)
        if item:
            p=Path(item).resolve()
            if p.parent==REPO and p.suffix=='.py' and (p.name.startswith('b') or
                                                      p.name in ('dual_scene.py','scenes.py')):
                chosen.add(p.name)
    assert {'b4517a_direct.py','b4517a_core.py','b4517a_capture.py'}<=chosen
    return sorted(chosen)


def input_name(law,k):
    return f'camera/{law}_{k:02d}.npz'


def output_name(law,k):
    return f'computed/{law}_{k:02d}.npz'


def export(dest):
    import b4517a_capture as producer
    assert dest.is_absolute() and dest!=REPO and not dest.exists()
    setup()
    assert digest(ROOT/'bound.json')==LOCK
    files=json.loads((ROOT/'bound.json').read_bytes())['files']
    assert producer.params()==weights()
    source=source_files()
    dest.mkdir()
    for key in [*source,*WEIGHTS,STANDALONE]:
        src=REPO/key
        assert not src.is_symlink()
        target=dest/key
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,target)
        assert digest(src)==digest(target)
    (dest/'camera').mkdir()
    for law in LAWS:
        for k in range(BLOCKS):
            f=path(law,k)
            assert digest(f)==files[f.relative_to(ROOT).as_posix()]
            with np.load(f,allow_pickle=False) as raw:
                mini={key:raw[key] for key in CAMERA}
            # No labels, trajectory, group index, flip labels, query, clock or answers.
            output=dest/input_name(law,k)
            with output.open('xb') as g:
                np.savez(g,**mini)
            with np.load(output,allow_pickle=False) as g:
                assert set(g)==set(CAMERA)
                for key,v in mini.items():
                    same(v,g[key])
    print('B4517A_EXPORT',len(source),len(CAMERA),len(LAWS)*BLOCKS,flush=True)


def check_tree():
    assert Path.cwd().resolve()==REPO and not (REPO/'.git').exists()
    required=set(source_files())|set(WEIGHTS)|{STANDALONE}
    required.update(input_name(law,k) for law in LAWS for k in range(BLOCKS))
    actual=set()
    for item in REPO.rglob('*'):
        assert not item.is_symlink()
        if item.is_file():
            actual.add(item.relative_to(REPO).as_posix())
    assert actual==required,(sorted(required-actual),sorted(actual-required))
    assert not ROOT.exists() and not (REPO/'computed').exists()
    return len(required)


def camera(file):
    with np.load(file,allow_pickle=False) as raw:
        if set(raw)!=set(CAMERA):
            raise ValueError('The camera archive has non-camera fields or missing data')
        return dict(raw)


def signature(record):
    """All integer and boolean outputs, retaining names, dtypes, shapes and order."""
    assert set(record)==set(DISCRETE)|set(NUMERIC)
    h=sha256()
    for name in DISCRETE:
        v=record[name]
        assert v.dtype.kind in 'biu'
        h.update((name+'|'+v.dtype.str+'|'+str(v.shape)+'\n').encode('ascii'))
        h.update(v.tobytes(order='C'))
    return h.hexdigest()


def infer(law):
    import b4517a_capture as producer
    assert Path.cwd().resolve()==REPO and not ROOT.exists() and not (REPO/'.git').exists()
    models=weights()
    frozen=api()
    for k in range(BLOCKS):
        raw=camera(REPO/input_name(law,k))
        # The production scheduler receives only the five prefix pairs. The
        # decoder receives one selected nine-pair input per continuation.
        prediction=producer.predict(raw,models,frozen)
        value=signature(prediction)
        save(REPO/output_name(law,k),**prediction)
        print('B4517A_DIRECT_BLOCK',law,k,value,flush=True)


def differences(want,got,indices):
    assert set(got)==set(want)==set(DISCRETE)|set(NUMERIC)
    assert got['policies'].shape==(SIZE,2,5,2,111,2)
    absolute,changed={},{}
    for name,x in got.items():
        y=want[name]
        assert (x.shape,x.dtype)==(y.shape,y.dtype)
        if name in NUMERIC:
            assert x.dtype.kind=='f' and np.isfinite(x).all() and np.isfinite(y).all()
            absolute[name]=float(np.max(np.abs(x-y)))
        else:
            changed[name]=int(np.count_nonzero(x!=y))
    diff=got['policies']!=want['policies']
    methods={code:int(diff[...,col,:].sum()) for code,col in indices.items()}
    return absolute,changed,methods


def compare(work):
    key,cfg,_=bound()
    assert key==LOCK and work!=REPO
    indices={k:cfg['policies'].index(v) for k,v in CODES.items()}
    seen,all_changes,methods=0,Counter(),Counter()
    maxima=Counter()
    head=sha256()
    for law in LAWS:
        for k in range(BLOCKS):
            expected=load(path(law,k,True))
            actual=load(work/output_name(law,k))
            signature_actual=signature(actual)
            head.update(bytes.fromhex(signature_actual))
            absolute,diff,by_method=differences(expected,actual,indices)
            for name,v in absolute.items():
                maxima[name]=max(maxima[name],v)
            all_changes.update(diff)
            methods.update(by_method)
            matches=signature(expected)==signature_actual
            assert matches==(not any(diff.values()))
            if not matches:
                print('B4517A_DISCREPANCY',law,k,json.dumps(diff,sort_keys=True),flush=True)
            seen+=1
    report=dict(lock=key,blocks=seen,packets=seen*SIZE*20,clocks=seen*SIZE*2,
                discrete_sha256=head.hexdigest(),answers=seen*SIZE*20*111*2,
                differences=dict(all_changes),method_differences=dict(methods),
                maximum_absolute_difference=dict(maxima))
    print('B4517A_DIRECT',json.dumps(report,sort_keys=True),flush=True)
    assert seen==80 and not any(all_changes.values()) and not any(methods.values())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['export','inspect','infer','compare'])
    p.add_argument('target',nargs='?')
    args=p.parse_args()
    if args.action=='export':
        export(Path(args.target).resolve())
    elif args.action=='inspect':
        count=check_tree()
        (REPO/'computed').mkdir()
        print('B4517A_INSPECT',count,flush=True)
    elif args.action=='infer':
        assert args.target in LAWS
        infer(args.target)
    else:
        compare(Path(args.target).resolve())
