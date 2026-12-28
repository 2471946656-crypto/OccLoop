"""Post hoc prediction flips, old transfer replay and calibration-independent checks."""
import b34
from b35 import np, ROOT, json, NAMES, MODES, Scorer, torch, single_batch, previous, release, csv, ci


def models():
    nets = []
    for state in torch.load(ROOT/'models.pt',weights_only=True):
        model = Scorer()
        model.load_state_dict(state)
        nets.append(model.eval())
    return nets


def flips(base):
    r = np.genfromtxt(ROOT/f'{base}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    report = {}
    for name in NAMES:
        a,b,c = [r[(r['method']==name)&(r['mode']==m)] for m in MODES]
        for key in ('seed','truth','ticks','decoy'):
            np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(a[key],c[key])
        y = a['truth']
        u,v = b['pred'],c['pred']
        report[name] = dict(flips=int((u!=v).sum()),broken=int(((u==y)&(v!=y)).sum()),
                            rescued=int(((u!=y)&(v==y)).sum()),
                            all_correct=int(((u==y)&(v==y)&(a['pred']==y)).sum()),
                            decoy_increase=ci((v==c['decoy']).astype(int)-(u==c['decoy']).astype(int)))
    return report


def replay(base):
    z,x,y = b34.load(base)
    t,p = b34.sensor(x,2,base,base==490000)
    with np.load(b34.ROOT/f'sensor{base}.npz') as f:
        np.testing.assert_array_equal(t,f['t2'])
        np.testing.assert_array_equal(p,f['p2'])
    pred,c = single_batch((z,t,p),models(),previous())
    pred,c = pred.reshape(len(y),-1),c.reshape(len(y),-1)
    result = {}
    with (ROOT/f'old{base}.csv').open('w',newline='') as stream:
        out = csv.writer(stream)
        out.writerow('seed truth method pred confidence matched'.split())
        for j,name in enumerate(NAMES):
            keep = release(c[:,j])
            err = pred[:,j]!=y
            result[name] = [int(err.sum()),int((err&keep).sum())]
            out.writerows(zip(np.arange(base,base+len(y)),y,[name]*len(y),pred[:,j],c[:,j],keep.astype(int)))
    return result


if __name__=='__main__':
    report = {b:flips(b) for b in (900000,1000000)}
    report.update({b:replay(b) for b in (480000,490000)})
    print(report)
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
