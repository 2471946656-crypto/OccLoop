"""Calibrate on development only, then compare with a stricter rectangle rule."""
from b171 import augment
from b173 import rectangles
from b17_eval import ROOT, np, torch, json, restore, neural, traditional, load, report, tune


def calibrate(net):
    x,y = load(172000)
    a = augment(x,y,np.random.default_rng(174))
    z = neural(net,np.concatenate([x,a]))
    t = np.concatenate([y,y])
    cfg = json.loads((ROOT/'config.json').read_text())
    cfg['net'] = tune(z,t,[('net',d,c,0) for d in [.15,.25,.35,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95]
                          for c in [.2,.4,.6,.9]])
    cfg['rgb'] = tune(z,t,[('rgb',cfg['net'][1],c,0) for c in [14,25,35,50,70,100]])
    (ROOT/'calibration.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(cfg,flush=True)
    return cfg


if __name__=='__main__':
    model = restore()
    with np.load(ROOT/'hard.npz') as f:
        model.load_state_dict({k:torch.from_numpy(v) for k,v in f.items()})
    cfg = calibrate(model)
    for start in (173000,174000,175000,176000,177000,178000):
        x,y = load(start)
        z = neural(model,x)
        inputs = dict(net=z,rgb=z,strict=traditional(rectangles(x,strict=True)))
        if start==178000:
            inputs.update(original=neural(restore(),x),rule=traditional(x))
        report(inputs,y,dict(cfg,strict=cfg['rule'],original=['net',.5,.4,0]),start,'cal')
