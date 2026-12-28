"""Compare prior-work regression controls and frozen three-outcome models on the same archive."""
import json
import numpy as np
import torch
from b44 import interval
from b445_policy import transform,unroll
from b446_policy import arrange
from b446_dev import OUT
from b446_model import inputs,decide,restore
from b446_contrast_fit import FOLDER,MODELS,KINDS,METHODS,construct,gains
from b446_bank import SUITES


def controls():
    nets = {}
    for key in MODELS:
        meta,base = restore(key)
        for kind in METHODS:
            net = base
            if kind in KINDS:
                net = construct(kind,meta['d'])
                net.load_state_dict(torch.load(FOLDER/(kind+'_'+key+'.pt'),weights_only=True,
                                               map_location='cpu'))
            nets[kind+'_'+key] = (meta,net.eval(),kind)
    return nets


def blind(z,mom,valid,nets):
    assert valid.all()
    data = dict(z=transform(z),mom=transform(mom),valid=transform(valid))
    feat = inputs(data,'axis')
    h,offers,baseline,k = feat
    allowed = offers&(np.arange(6)!=baseline[:,None])
    def convert(a):
        return unroll(a.reshape(-1,80,*a.shape[1:]))
    out = dict(anisodp=convert(baseline.astype('i1')),offers=convert(offers))
    for name,args in nets.items():
        proposed = gains(feat,*args)
        assert np.isfinite(proposed).all()
        predicted = decide(proposed,offers,baseline)
        out[name] = convert(predicted.astype('i1'))
        out['gain_'+name] = convert(np.where(allowed,proposed,0.))
    return out


def replay(obs,nets,switched):
    arrays = [obs[k] for k in ('z','mom','ok')]
    if switched:
        arrays = [arrange(a[:96]) for a in arrays]
    parts = [blind(*(v[i:i+8] for v in arrays),nets) for i in range(0,len(arrays[0]),8)]
    out = {k:np.concatenate([w[k] for w in parts]) for k in parts[0]}
    if switched:
        out = {k:arrange(v,True) for k,v in out.items()}
    label = 'switched' if switched else 'stable'
    # The reference labels, identities, and list are deliberately opened after the calls.
    with np.load(OUT/(label+'.npz'),allow_pickle=False) as ref:
        for k in ('seed','truth','common'):
            out[k] = ref[k]
        for k in ('anisodp','offers'):
            np.testing.assert_array_equal(out[k],ref[k])
        for key in MODELS:
            np.testing.assert_array_equal(out['original_'+key],ref[key])
    return out


def metrics(d,groups=4,switched=False):
    mask = d['common'][:,:,None]
    y = d['truth'][:,:,None]
    initial = d['anisodp']
    bad = initial!=y
    compare = d['offers']&(np.arange(6)!=initial[...,None])
    target = (np.arange(6)==y[...,None]).astype(int)-(initial==y)[...,None]
    valid = mask&compare.any(-1)
    def count(t):
        return int((t&mask).sum())
    def diff(x):
        delta = (x*mask).sum((1,2))
        if switched:
            delta = delta.reshape(4,-1).sum(0)
        return interval(delta,groups)
    summary = dict(decisions=count(np.ones_like(initial,bool)),comparable=int(valid.sum()),
                   dp_errors=count(bad),dp_persistent=count(bad.all(2,keepdims=True)))
    for key in MODELS:
        main = d['original_'+key]!=y
        part = {}
        for kind in METHODS:
            name = kind+'_'+key
            pred = d[name]
            g = d['gain_'+name].astype('d')
            err = pred!=y
            squared = ((g-target)**2*compare).sum(3)/compare.sum(3).clip(min=1)
            row = dict(errors=count(err),first=count(err[:,:,:1]),persistent=count(err.all(2,keepdims=True)),
                       changed=count(pred!=initial),rescued=count(~err&bad),harmed=count(err&~bad),
                       both_wrong=count((pred!=initial)&bad&err),net_vs_dp=diff(bad.astype(int)-err),
                       saved_by_original=diff(err.astype(int)-main),mse=float(squared[valid].mean()),
                       changes_from_original=count(pred!=d['original_'+key]))
            assert row['changed']==row['rescued']+row['harmed']+row['both_wrong']
            assert row['net_vs_dp'][0]==row['rescued']-row['harmed']
            part[kind] = row
        summary[key] = part
    return summary


def summarize(stable,moved):
    doc = {}
    for tag,idx,names in SUITES:
        doc[tag] = metrics({k:v[idx] for k,v in stable.items()})
        for label,piece in zip(names,np.split(np.asarray(idx),4)):
            doc[label] = metrics({k:v[piece] for k,v in stable.items()},1)
    doc['switched'] = metrics(moved,1,True)
    return doc


def observations():
    # Rebuild only the policy inputs from the public files, no training cache.
    from b446_bank import ALL,file
    from b444_physics import measured
    from b446_features import moments
    from b446_dev import axis_dp
    from b44_evidence import singles
    parts = []
    for j in ALL:
        with np.load(file(j),allow_pickle=False) as f:
            c = singles(f['restored'])
        values = measured(c)
        z = np.concatenate([values['logit'],axis_dp(c)[...,None]],2)
        parts.append(dict(z=z.reshape(80,4,6,17),mom=moments(c).reshape(80,4,16),
                          ok=values['ok'].reshape(80,4)))
    return {k:np.stack([r[k] for r in parts]) for k in parts[0]}


if __name__=='__main__':
    torch.set_num_threads(2)
    nets = controls()
    measurements = observations()
    stable = replay(measurements,nets,False)
    switched = replay(measurements,nets,True)
    result = summarize(stable,switched)
    for name,values in [('stable',stable),('switched',switched)]:
        np.savez_compressed(FOLDER/(name+'.npz'),**values)
    (FOLDER/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for tag in ('new','repeat','switched'):
        for seed in MODELS:
            print(tag,seed,[result[tag][seed][m]['errors'] for m in METHODS])
