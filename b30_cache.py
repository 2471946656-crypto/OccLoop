"""Fixed B20.2 matcher and B22 confidence. Only first additional pair is scored."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from b30_bank import TEST,ROOT,R,N
from b22_obs import extract,trained,state,align,PERM
from b22_model import posterior
from b212 import cues
from b25_model import prefix,restore


@torch.no_grad()
def build(s,combined=False):
    net = trained(20)
    outputs = []
    for r in range(R):
        with np.load(ROOT/f'patch{s}_{r}.npz') as f:
            x = torch.from_numpy(f['patch']).float().mean(-1)/255
            if combined:
                with np.load(ROOT/f'combo{s}_{r}.npz') as h:
                    z = torch.from_numpy(h['patch']).float().mean(-1)/255
                x = torch.cat([x[:,:7],z],1)
            if r==0:
                y = (f['perm'][:,None]==PERM).all(-1).argmax(-1)
                twins = f['twins']
        if r==0:
            base = extract(x[:,:7])
            init = torch.from_numpy(posterior(base,22))
            d = dict(pre=init[:,:1],ctx=base['ctx'],prefix=cues(x[:,:3]))
            a = restore(23).plan(prefix(d))[1].argmax(1)
            first = x[:,:3].clone()
        else:
            assert torch.equal(x[:,:3],first)
        chunks = []
        for sl in torch.arange(N).split(48):
            v = x[sl]
            ref = state(net,torch.cat([v[:,0],v[:,1]],2))
            batch = []
            for action in range(8):
                p = torch.cat([v[:,2],v[:,3+action]],2)
                path = {k:base[k][sl].clone() for k in ('scores','saturation','ctx')}
                path['scores'][:,1] = align(torch.stack([ref,state(net,p)],1))
                path['saturation'][:,1] = (p>.94).float().mean((1,2,3,4))
                batch.append(posterior(path,22)[:,1])
            chunks.append(np.stack(batch,1))
        out = np.concatenate(chunks)
        if r==0:
            np.testing.assert_allclose(out[np.arange(N),base['actions'][:,0]],init[:,1].numpy(),atol=1e-5)
        outputs.append(out)
    if combined:
        with np.load(ROOT/f'cache{s}.npz') as ref:
            np.testing.assert_allclose(np.stack(outputs)[:,:,:4],ref['out'][:,:,:4],atol=1e-5)
            np.testing.assert_allclose(np.stack(outputs)[:,:,4],ref['out'][:,np.arange(N),a],atol=1e-5)
        np.savez_compressed(ROOT/f'combined{s}.npz',out=np.stack(outputs)[:,:,4:])
        return
    np.savez_compressed(ROOT/f'cache{s}.npz',y=y,twins=twins,out=np.stack(outputs),action=a.numpy(),
                        **{k:v.numpy() for k,v in d.items()})
    print(s,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build,TEST))
