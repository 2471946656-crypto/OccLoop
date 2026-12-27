"""Fine-tune only on source RGB with randomized shared overlays."""
from b17_eval import *
from b17_net import objective


def augment(x,p,g):
    out = x.copy()
    for pair,pts in zip(out,p):
        for view,gt in zip(pair,pts):
            if g.random()<.18:
                continue
            for _ in range(20):
                u,v = g.integers([7,7],[89,65])
                if np.min(np.linalg.norm(gt-[u,v],axis=1))>10:
                    break
            a,b = g.integers(3,6,2)
            rgb = g.integers(25,230,3)
            for im in view:
                du,dv = g.integers(-1,2,2) if g.random()<.5 else (0,0)
                im[v+dv-b:v+dv+b,u+du-a:u+du+a] = rgb
    return out


def fit(hard=False):
    torch.set_num_threads(2)
    torch.manual_seed(171)
    g = np.random.default_rng(171)
    x,p = load(170000)
    model = restore().train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    for epoch in range(4):
        ids = g.permutation(len(x))[:960]
        batch = augment(x[ids],p[ids],g)
        changed = (batch[:,:,1] != x[ids,:,1]).any(-1)
        for start in range(0,len(batch),48):
            opt.zero_grad()
            loss = objective(model,tensor(batch[start:start+48]),torch.from_numpy(p[ids[start:start+48]]))
            if hard:
                # Penalize confident false peaks on training overlays.
                mask = torch.from_numpy(changed[start:start+48]).flatten(0,1)[:,1::3,1::3]
                if mask.any():
                    h,_ = model(tensor(batch[start:start+48]))
                    loss = loss + .4*F.softplus(h[mask]).mean()
            loss.backward()
            opt.step()
        print(epoch,loss.item(),flush=True)
    np.savez(ROOT/('hard.npz' if hard else 'augmented.npz'),**{k:v.numpy() for k,v in model.state_dict().items()})


if __name__=='__main__':
    fit()
