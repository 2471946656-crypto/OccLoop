"""Follow-up with shared batch textures and camera registration error."""
from b15 import ROOT,load,train,encode,scores,unit,soft,rule,MASK,ROT,P,np,csv,json


def robust(x,threshold,sharp,clip,channel):
    chroma = x[...,0]-x[...,2]
    # Downweight low saturation (occluder) and overexposed pixels.
    signal = np.minimum(chroma-threshold,0)-np.maximum(x[...,0]-1.01,0)
    w = soft(signal*sharp)
    raw = x.mean(-1) if channel==3 else x[...,channel]
    a = (raw*w).sum(-1)
    if clip:
        med = np.median(a,axis=-1,keepdims=True)
        a = np.clip(a,med-clip,med+clip)
    d,_ = unit(a)
    return scores(d[:,0],d[:,1])[0].argmax(1)


def fit():
    x,y = load(155000)
    for name,mode in [('select',[1,1]),('mean',[0,0]),('only_write',[1,0]),('only_read',[0,1])]:
        np.savez(ROOT/f'{name}.npz',*train(x,y,mode))
    x,y = load(156000)
    grid = [(t,s,b,c) for t in [.3,.65,1.] for s in [0,3,9]
            for b in [0,.18,.34] for c in range(4)]
    cfg = min(grid,key=lambda p:(robust(x,*p)!=y).sum())
    (ROOT/'robust.json').write_text(json.dumps(cfg)+'\n')
    print(cfg)


def replay(start):
    x,y = load(start)
    cfg = json.loads((ROOT/'robust.json').read_text())
    pred = dict(robust=robust(x,*cfg),green=rule(x,.25,0,1))
    for name,write,read in [('select',1,1),('mean',0,0),('only_write',1,0),('only_read',0,1),
                             ('disable_write',0,1),('disable_read',1,0),('learned',1,1)]:
        key = 'select' if name.startswith('disable') else name
        with np.load(ROOT/f'{key}.npz') as f:
            w = list(f.values())
        d,c = encode(w,x[:,0],write)
        q,s = encode(w,x[:,1],read)
        pred[name] = scores(d,q)[0].argmax(1)
        if name=='select':
            np.savez_compressed(ROOT/f'memory{start}.npz',memory=d,write=c[3],read=s[3])
    with (ROOT/f'{start}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','truth',*pred])
        writer.writerows(zip(range(start,start+len(y)),y,*pred.values()))
    idx = np.random.default_rng(15).integers(len(y),size=(10000,len(y)))
    stats = {}
    for name,a in pred.items():
        delta = (a!=y).astype(int)-(pred['select']!=y)
        stats[name] = dict(errors=int((a!=y).sum()),part_errors=int((P[a]!=P[y]).sum()),
            ci=np.percentile(delta[idx].mean(1),[1.25,98.75]).round(5).tolist())
    (ROOT/f'{start}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(start,stats)


if __name__=='__main__':
    fit()
    replay(157000)
    replay(158000)
