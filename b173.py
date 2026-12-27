"""Hard negative follow-up with a simulator-aware traditional challenger."""
from b17_eval import ROOT, np, torch, json, restore, neural, traditional, load, report


def rectangles(x,strict=False):
    out = x.copy()
    for side,top in out.reshape(-1,2,72,96,3):
        # Flat rectangular runs with matching RGB in the second camera.
        code = top.astype(np.int32) @ [1,256,65536]
        corners = (code!=np.roll(code,1,0)) & (code!=np.roll(code,1,1))
        for v,u in zip(*np.where(corners & (np.ptp(top,axis=-1)>33))):
            c = code[v,u]
            w = int(np.argmax(np.r_[code[v,u:]!=c,True]))
            if not 5<=w<=12:
                continue
            h = int(np.argmax(np.r_[code[v:,u]!=c,True]))
            if not 5<=h<=12 or not (code[v:v+h,u:u+w]==c).all():
                continue
            if strict:
                if w%2 or h%2 or (code==c).sum()!=w*h:
                    continue
                if (side==top[v,u]).all(-1).sum()!=w*h:
                    continue
            if (side[v:v+h,max(0,u-6):u+w+6]==top[v,u]).all(-1).sum()>=w*h:
                top[v:v+h,u:u+w] = 0
    return out


def run(start):
    cfg = json.loads((ROOT/'config.json').read_text())
    x,y = load(start)
    model = restore()
    with np.load(ROOT/'hard.npz') as f:
        model.load_state_dict({k:torch.from_numpy(v) for k,v in f.items()})
    z = neural(model,x)
    dual = cfg['rule'][0]=='dual'
    inputs = dict(net=z,rgb=z,rule=traditional(x,dual),rectangle=traditional(rectangles(x),dual))
    if start==177000:
        inputs['original'] = neural(restore(),x)
    report(inputs,y,dict(cfg,rectangle=cfg['rule'],original=cfg['net']),start,'hard')


if __name__=='__main__':
    for s in (173000,174000,175000,176000,177000):
        run(s)
