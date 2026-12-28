"""B45.14 cost choices use the ramp arm of the two development splits only."""
import json
import numpy as np
from b4514_grid import ROOT, SPLITS, file, shards, save, digest
from b4514_packets import blind, concatenate, packets, paths, references
from b4514_evidence import fit_meter, readings, MOMENTS
from b4514_rank import (select_geometry, calibrate, FROZEN, MODES, training_pairs, fit_rank,
                        components, predict_rank, choose, comparison, decisions, METHODS)


def inputs():
    return [ROOT/'design.npz']+[file(split,law,i) for split in ('fit','select')
                               for law in SPLITS[split] for i in shards(split,law)]


def development(split):
    if split not in ('fit','select'):
        raise ValueError('No test inputs in model development')
    return concatenate([packets(split,k,(1,)) for k in SPLITS[split]])


def fit(a,b):
    x,y = blind(a),blind(b)
    meter = fit_meter(x,a['target'])
    p,q = paths(x['center']),paths(y['center'])
    tx,ty = references(a),references(b)
    train,valid = readings(x,meter),readings(y,meter)
    geo = select_geometry(q,ty['truth'])
    controls = [geo['best'],geo['plain'],FROZEN]
    classical = calibrate(q,valid,ty['truth'],controls,range(len(MOMENTS)))
    shared = calibrate(q,valid,ty['truth'],controls,range(len(MOMENTS)+1))
    model = dict(meter=meter,geo=geo,classical=classical,shared=shared)
    pairs = training_pairs(p,tx)
    alternatives = {}
    for skip,tag in [(False,'learned'),(True,'skip_meter')]:
        tr = components(p,train,skip)
        val = components(q,valid,skip)
        nets = [fit_rank(tr,pairs,mode) for mode in MODES]
        errors = [comparison(ty['truth'],choose(q,predict_rank(val,net))[0]) for net in nets]
        model[tag] = nets[int(np.argmin(errors))]
        alternatives[tag] = dict(modes=MODES,errors=errors)
    ans,_,_ = decisions(q,y,model)
    model['selection'] = dict(variants=alternatives,packets=len(ans),
                              counts={m:comparison(ty['truth'],ans[:,i]) for i,m in enumerate(METHODS)})
    return model


if __name__=='__main__':
    model = fit(development('fit'),development('select'))
    model['sha256'] = {p.relative_to(ROOT).as_posix():digest(p) for p in inputs()}
    save(ROOT/'model.json',model)
    print(json.dumps(model['selection']))
    print('DP',model['classical']['selected'],model['shared']['selected'])
    print('learned',model['learned']['mode'],model['learned']['parameters'])
