"""New independent evaluation of the fixed gated fusion rule."""
import sys
import torch
from b33 import np, ROOT, json, load, Memory, acquire, encode, release, compare
from b33_dp import smooth
from b33_bank import build, Path, ProcessPoolExecutor


@torch.no_grad()
def run(base,net):
    z,x,y = load(base)
    n = len(z)
    results = {}
    raw = {}
    for k in (3,5):
        for drop in (True,False):
            key = f'{k}_'+('loss' if drop else 'noise')
            sigma = np.full(n,.012 if base==440000 else .024)
            ticks,p,lost = acquire(x,k,np.zeros(n,int),sigma,drop,base+k)
            g = -smooth(z,ticks,p)
            m = net(encode(z,ticks,p,sigma)[0])[0].numpy()
            # Equal weight after scene-wise scaling, unless every scheduled pair arrived.
            fused = g/g.std(1,keepdims=True).clip(.001)+m/m.std(1,keepdims=True).clip(.001) if drop else g
            errors = {}
            stats = {}
            raw[key+'_ticks'] = ticks
            for name,score in [('dp',g),('memory',m),('fusion',fused)]:
                pred = score.argmax(1)
                c = np.diff(np.sort(score)[:,-2:],axis=1).ravel()
                if name=='memory':
                    c = torch.tensor(m).softmax(1).max(1).values.numpy()
                keep = release(c)
                raw[key+'_'+name] = np.column_stack([y,pred,keep,score])
                errors[name] = ((pred!=y)&keep).astype(int)
                stats[name] = [int(errors[name].sum()),int((pred!=y).sum())]
            stats['saved'] = {name:compare(errors[name]-errors['fusion']) for name in ('dp','memory')}
            results[key] = stats
            print(base,key,stats,flush=True)
    np.savez_compressed(ROOT/f'fusion{base}.npz',**raw)
    return results


if __name__=='__main__':
    banks = [440000,450000]
    if len(sys.argv)>1:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,[(b,j,Path(sys.argv[1])) for b in banks for j in range(5)]))
    net = Memory()
    net.load_state_dict(torch.load(ROOT/'weights.pt',weights_only=True)[0])
    net.eval()
    (ROOT/'fusion.json').write_text(json.dumps({b:run(b,net) for b in banks},indent=2)+'\n')
