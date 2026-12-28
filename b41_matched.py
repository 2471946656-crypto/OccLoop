"""Control for an imaging pipeline change during the B41.2 shift."""
from b41_bank import ROOT, np, RUNS, setup, images, extract, PERMS, ProcessPoolExecutor, sys
from b31_scene import motion
from b35_bank import profile


def build(j):
    rows = []
    kind = (900000,1000000)[((j+152)//2)%2]

    def trajectory(t,p,perm):
        params,amplitude = p
        z = motion(t,params,perm)
        z[:,:,0] += profile(t,kind)[:,None]*amplitude
        return z

    with np.load(ROOT/f'run{j+152}.npz') as s:
        hom = s['hom']
        for seed,params,amp,label in zip(s['seed'],s['params'],s['amplitude'],s['label']):
            h,poly = setup(seed,3,True,hom)
            frames,drift,width = images(seed,(params,amp),PERMS[3][label],h,poly,True,trajectory)
            x,ok = extract(frames,h,3)
            rows.append((seed,label,h,len(poly),np.resize(poly,(24,2)),drift,width,x,ok,frames))
    keys = 'seed truth hom vertices poly drift width centers valid frames'.split()
    np.savez_compressed(ROOT/f'matched_{j:02d}.npz',**dict(zip(keys,map(np.stack,zip(*rows)))))
    print(j,flush=True)


def stream(j):
    with np.load(ROOT/f'matched_{j:02d}.npz') as s,np.load(ROOT/f'combined_{j+16:02d}.npz') as t:
        return tuple(np.concatenate([s[k][:80],t[k],s[k][80:]]) for k in ['seed','truth','centers'])


def evaluate():
    from b412 import thresholds,run,summary,torch,json
    from b41_audit import audit
    torch.set_num_threads(2)
    with np.load(ROOT/'reference.npz') as f:
        ref = f['mu'],f['scale'],f['precision']
        cut = f['cutoff']
        bounds = thresholds(f['calibration'])
    rows = [run(j,ref,cut,bounds,stream) for j in range(RUNS)]
    bank = {k:np.stack([row[k] for row in rows]) for k in rows[0]}
    with np.load(ROOT/'follow_policy.npz') as prev:
        for key in ['seed','truth','common']:
            np.testing.assert_array_equal(bank[key],prev[key])
        for key in ['centers','pred','b402']:
            np.testing.assert_array_equal(bank[key][:,80:160],prev[key][:,80:160])
    np.savez_compressed(ROOT/'matched_policy.npz',**bank)
    report = dict(bounds=bounds.tolist(),audit=audit(bank,bounds))
    for key,start,stop in [('all',0,240),('before',0,80),('novel',80,160),('after',160,240)]:
        mask = (np.arange(240)>=start)&(np.arange(240)<stop)
        row = summary(bank,mask)
        report[key] = row
        print(key,row['flagged'],row['changed'],[v['errors'] for v in row['results'].values()],row['saved']['fixed'])
    (ROOT/'matched.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    if '--render' in sys.argv:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,range(RUNS)))
    evaluate()
