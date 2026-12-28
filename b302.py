"""Post hoc interaction check. Reuse the planned light and sensor draws at each pose."""
import json
from itertools import permutations
from b30_bank import TEST,N,R,ROOT,geometry,render,Path,ProcessPoolExecutor,sys,np
from b30_cache import build


def check(s,p,edge):
    geo = geometry(edge)
    with np.load(ROOT/f'cache{s}.npz') as f:
        action,twins = f['action'],f['twins']
    z = np.stack([render(s+i,p,t,geo,int(action[i]))[0] for i,t in enumerate(twins)])
    for r in range(R):
        with np.load(ROOT/f'patch{s}_{r}.npz') as f:
            np.testing.assert_array_equal(z[:,r,0],f['patch'][np.arange(N),3+action])
        np.savez_compressed(ROOT/f'combo{s}_{r}.npz',patch=z[:,r])
    distinct = []
    for flag in (True,False):
        for i in np.where(twins==flag)[0][:6]:
            raw = {render(s+int(i),p,flag,geo,override=perm)[0].tobytes() for perm in permutations(range(3))}
            distinct.append(dict(scene=int(s+i),twin=flag,unique=len(raw)))
    (ROOT/f'perm{s}.json').write_text(json.dumps(distinct,indent=2)+'\n')
    build(s,True)
    print(s,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(check,TEST,(237000,238000,239000),[Path(sys.argv[1])]*3))
