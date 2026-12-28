"""Historical diagnostics only. These outcomes are not new tests."""
import json
import numpy as np
import torch
from b445_bank import file,OUT as PREVIOUS
from b445 import CACHE
from b445_model import restore as old
from b445_policy import transform,unroll
from b44_evidence import singles
from b446_dev import OUT,axis_dp,load
from b446_model import RUNS,criterion,restore,predict,inputs
from b446_policy import insert


def validate():
    val = load('val')
    summary = {}
    for name in RUNS:
        meta,net = restore(name)
        data = inputs(val,name)
        pred,_ = predict(data,meta,net)
        report = criterion(pred,val,data[2])
        assert report==meta['selected'][:3],(name,report)
        summary[name] = report
    print('verified reload',summary,flush=True)
    return summary


def compare():
    with np.load(PREVIOUS/'stable.npz') as f:
        b = {k:f[k] for k in ['anisodp','memory','prior_pool','common','seed','truth','ok']}
    with np.load(CACHE/'observations.npz') as f:
        z = f['logit']
        np.testing.assert_array_equal(f['seed'],b['seed'])
    original = old('memory')
    extended = {}
    for j in range(0,len(z),8):
        part = slice(j,j+8)
        observations = []
        for idx in range(j,j+8):
            with np.load(file(idx)) as f:
                np.testing.assert_array_equal(f['seed'],b['seed'][idx])
                observations.append(singles(f['restored']))
        scores = axis_dp(np.concatenate(observations)).reshape(8,80,4,6)
        valid = b['ok'][part]
        np.testing.assert_array_equal(np.where(valid,scores.argmax(3),-1),b['anisodp'][part])
        zz = np.concatenate([z[part],scores[...,None]],4)
        for size in (16,17):
            votes,w = insert(transform(zz[...,:size]),transform(valid),original,False)
            for k,name in [('inserted','memory'),('physical17','prior_pool')]:
                restored = np.where(valid,unroll(votes[k]),-1)
                if size==16:
                    np.testing.assert_array_equal(restored,b[name][part])
                else:
                    extended.setdefault(k,[]).append(restored.astype('i1'))
            if size==17:
                extended.setdefault('weight',[]).append(unroll(w[...,-1]).astype('f'))
    b.update({k:np.concatenate(v) for k,v in extended.items()})
    np.savez_compressed(OUT/'diagnostic.npz',**b)
    result = {}
    for key,idx in [('previous_new',slice(128)),('harmonic',slice(96,128)),('previous_old',slice(128,None))]:
        keep = b['common'][idx]
        y = b['truth'][idx][keep,None]
        result[key] = dict(trials=int(keep.sum())*4,
                           weight=float(b['weight'][idx][keep].mean()),
                           errors={k:int((b[k][idx][keep]!=y).sum()) for k in
                                   ('anisodp','memory','inserted','prior_pool','physical17')})
        print(key,result[key],flush=True)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    result = dict(validation=validate(),diagnostic=compare())
    (OUT/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
