"""Post-hoc robustness study. No retuning of operating points."""
from b17_eval import ROOT, np, torch, json, restore, neural, traditional, load, report


def suppress(x):
    # Reject flat synthetic patches anywhere, without using their color or alignment.
    out = x.copy()
    for frame in out.reshape(-1,2,72,96,3):
        image = frame[1]
        flat = np.ptp(image,axis=-1)>33
        for i in range(4):
            for j in range(4):
                flat[:-3,:-3] &= (image[:-3,:-3]==image[i:i+69,j:j+93]).all(-1)
        y,x0 = np.where(flat[:-3,:-3])
        for i in range(4):
            for j in range(4):
                image[y+i,x0+j] = 0
    return out


def followup(start):
    cfg = json.loads((ROOT/'config.json').read_text())
    x,y = load(start)
    model = restore()
    original = neural(model,x)
    with np.load(ROOT/'augmented.npz') as f:
        model.load_state_dict({k:torch.from_numpy(v) for k,v in f.items()})
    z = neural(model,x)
    dual = cfg['rule'][0]=='dual'
    inputs = dict(net=z,rgb=z,original=original,rule=traditional(x,dual),
                  flat_rule=traditional(suppress(x),dual))
    report(inputs,y,dict(cfg,original=cfg['net'],flat_rule=cfg['rule']),start,'extra')


if __name__=='__main__':
    for s in (173000,174000,175000,176000):
        followup(s)
