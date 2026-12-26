"""B07.1 approximate expected whole-group success under noisy inspections."""
from b07 import np, MASK, data, priors, soft, tune, run, ROOT


def select(p,r):
    # For each queried lane, integrate max_h p(h) f(crop|owner(h)).
    # Equal mixture of the three reference Gaussians as proposal.
    z = np.random.default_rng(17).normal(size=(32,16))*8
    z = np.concatenate([z,-z])
    best = (p[:,:,None,None]*MASK).max(1)
    out = []
    for i in range(0,len(p),100):
        ref = r[i:i+100].reshape(-1,3,16)
        crops = (ref[:,:,None]+z).reshape(len(ref),-1,16)
        dist = ((crops[:,:,None]-ref[:,None])**2).sum(-1)
        ratio = 3*soft(-dist/128)
        value = (best[i:i+100,None]*ratio[:,:,None]).max(-1).mean(1)
        out.extend(value.argmax(1))
    return np.array(out)


def challenge():
    x,ref,obs,y = data(20000)
    p,_ = priors(x,tune())
    logp = np.log(p.clip(1e-30))
    temp = min([.5,.75,1,1.25,1.5,2],key=lambda t:
               -np.log(soft(logp/t)[np.arange(len(y)),y].clip(1e-30)).mean())
    (ROOT/'temperature.txt').write_text(str(temp)+'\n')

    def extra(p,b,r):
        calibrated = soft(np.log(p.clip(1e-30))/temp)
        return dict(bayes_rule=(b,select(b,r)),bayes_loop=(calibrated,select(calibrated,r)))
    for start in [40000,50000]:
        run(start,extra)


if __name__=='__main__':
    challenge()
    run(50000,sigma=16)
