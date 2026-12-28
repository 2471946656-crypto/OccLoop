"""Direction consistency of frozen B44-DP decisions. Uses stored centers, never new images."""
import numpy as np
import torch
from b446_bank import OUT, ALL, file, TIMES, P
from b444_physics import measured
from b44_evidence import singles
from b446_dev import axis_dp
from b446_features import moments
from b446_model import inputs, predict, restore
from b445_policy import transform, unroll
from b446_policy import arrange

ROOT = OUT/'reverse'
SEEDS = ('axis','again','third')
ORDER = np.array([9,8,7,6,5,4,3,2,1,0,11,10])
INVERSE = np.array([np.flatnonzero((P==p.argsort()).all(1)).item() for p in P],dtype='i1')


def flip(c):
    return c[...,ORDER,:,:]*np.array([1.,-1.])


def scan():
    np.testing.assert_allclose(TIMES[:12],1.-TIMES[ORDER],atol=1.e-13,rtol=0.)
    parts = []
    worst = 0.
    for j in ALL:
        with np.load(file(j),allow_pickle=False) as f:
            c = singles(f['restored'])
        v = np.concatenate([c,flip(c)])
        assert np.isfinite(v).all()
        prior = measured(v)['logit']
        first = axis_dp(v)
        stronger = axis_dp(v,10.)
        for z in (first,stronger):
            a,b = np.split(z,2)
            worst = max(worst,float(np.max(abs(a-b[:,INVERSE]))))
        parts.append(dict(z=np.concatenate([prior,first[...,None]],2).reshape(2,80,4,6,17),
                          mom=moments(v).reshape(2,80,4,16),
                          beta10=stronger.argmax(1).reshape(2,80,4).astype('i1')))
        if j%16==15:
            print('measured',j+1,flush=True)
    return {k:np.stack([r[k] for r in parts],1) for k in parts[0]},worst


def infer(z,mom,nets):
    order = dict(z=transform(z),mom=transform(mom),
                 valid=transform(np.ones(z.shape[:3],bool)))
    f = inputs(order,'axis')
    def pack(x):
        return unroll(x.reshape(-1,80).astype('i1'))
    pred = {k:pack(predict(f,*net)[0]) for k,net in nets.items()}
    return dict(pred,anisodp=pack(f[2]))


def replay(arrays,nets,switched):
    out = {}
    for direction in range(2):
        z,m,b = [arrays[k][direction] for k in ('z','mom','beta10')]
        if switched:
            z,m,b = [arrange(x[:96]) for x in (z,m,b)]
        batches = [infer(z[j:j+8],m[j:j+8],nets) for j in range(0,len(z),8)]
        cand = {k:np.concatenate([u[k] for u in batches]) for k in batches[0]}
        cand['beta10'] = b
        for k,v in cand.items():
            if switched:
                v = arrange(v,True)
            if direction:
                out['reverse_'+k] = INVERSE[v]
            else:
                out[k] = v
    for name in SEEDS:
        same = out[name]==out['reverse_'+name]
        out['guard_'+name] = np.where(same,out[name],out['anisodp'])
    return out


def reference(out,tag):
    with np.load(OUT/(tag+'.npz'),allow_pickle=False) as f:
        assert f['ok'].all()
        for k in ('anisodp','beta10',*SEEDS):
            np.testing.assert_array_equal(out[k],f[k],err_msg=k)
        for k in ('seed','truth','common'):
            out[k] = f[k]
    return out


def main():
    torch.set_num_threads(2)
    nets = {key:restore(key) for key in SEEDS}
    arrays,delta = scan()
    recorded = {tag:replay(arrays,nets,moved) for tag,moved in [('stable',False),('switched',True)]}
    ROOT.mkdir(parents=True,exist_ok=True)
    for tag,d in recorded.items():
        reference(d,tag)
        np.savez_compressed(ROOT/(tag+'.npz'),**d,order=ORDER,inverse=INVERSE,
                            max_cost_discrepancy=delta)
        print(tag,d['axis'].shape,delta,flush=True)


if __name__=='__main__':
    main()
