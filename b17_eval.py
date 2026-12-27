"""Prompt-free group recovery. Global partial assignment permits unmatched objects."""
import csv
import json
import numpy as np
from b17_net import ROOT,torch,F,tensor,load,restore


def assign(score):
    states = {0:(0.,())}
    for row in score:
        nxt = {}
        for mask,(value,links) in states.items():
            for j in [-1,*np.flatnonzero(row>0)]:
                if j>=0 and mask&(1<<j):
                    continue
                key = mask if j<0 else mask|(1<<j)
                val = value+(row[j] if j>=0 else 0)
                if key not in nxt or val>nxt[key][0]:
                    nxt[key] = val,links+(int(j),)
        states = nxt
    return max(states.values())[1]


def color(image,xy):
    result = []
    for u,v in xy.astype(int):
        pixels = image[max(0,v-2):v+3,max(0,u-2):u+3].reshape(-1,3)
        result.append(np.median(pixels,0))
    return np.array(result).reshape(-1,3)


def components(image):
    mask = np.ptp(image,axis=2)>33
    seen = set(zip(*np.where(mask)))
    out = []
    while seen:
        queue = [seen.pop()]
        for y,x in queue:
            for q in [(y,x-1),(y,x+1),(y-1,x),(y+1,x)]:
                if q in seen:
                    queue.append(q)
                    seen.remove(q)
        if len(queue)<6:
            continue
        y,x = np.array(queue).T
        area = len(queue)
        side = min(np.ptp(x),np.ptp(y))+1
        size = min(area,side**2)
        out.append((size,x.mean(),y.mean(),*np.median(image[y,x],0),area))
    return np.array(sorted(out,reverse=True)[:8]).reshape(-1,7)


def color_score(a,b,size):
    def desc(v):
        return v/(v.sum(1,keepdims=True)+1)*255
    diff = desc(a[:,2:5])[:,None]-desc(b[:,2:5])[None]
    return -np.linalg.norm(diff,axis=2)-size*np.abs(np.log(a[:,5,None]/b[None,:,5]))


def support(top,side):
    # No projection constants. Require independent color and area support.
    if not len(side):
        return np.zeros_like(top)
    cost = color_score(top[:,1:],side[:,1:],12)
    out = top.copy()
    out[cost.max(1)<-36,0] = 0
    return out


def traditional(frames,dual=False):
    out = []
    for pair in frames:
        a,b = [components(image[1]) for image in pair]
        if dual:
            a,b = [support(t,components(im[0])) for t,im in zip((a,b),pair)]
        out.append((a,b))
    return out


@torch.no_grad()
def neural(net,frames):
    records = []
    for i in range(0,len(frames),64):
        batch = frames[i:i+64]
        h,d = net(tensor(batch))
        peak = (h==F.max_pool2d(h,3,1,1))&(h>-3)
        for j,image in enumerate(batch.reshape(-1,2,72,96,3)):
            v,u = torch.where(peak[j])
            score = h[j,v,u]
            idx = score.argsort(descending=True)[:8]
            xy = np.stack([3*u[idx].numpy()+1,3*v[idx].numpy()+1],1)
            desc = d[j,:,v[idx],u[idx]].T.numpy()
            records.append(np.column_stack([score[idx].sigmoid().numpy(),xy,
                color(image[1],xy),np.ones(len(xy)),desc]))
    return list(zip(records[::2],records[1::2]))


def predict(record,cfg):
    mode,det,cut,size = cfg
    a,b = [v[v[:,0]>=det,1:] for v in record]
    if mode=='net':
        score = -np.sum((a[:,None,6:]-b[None,:,6:])**2,axis=2)
    else:
        score = color_score(a,b,size)
    return a[:,:2],b[:,:2],assign(score+cut)


def ids(xy,truth):
    if len(xy)!=(truth[:,0]>=0).sum():
        return None
    dist = np.linalg.norm(xy[:,None]-truth[None],axis=2)
    dist[:,truth[:,0]<0] = np.inf
    best = dist.argmin(1)
    if len(set(best))!=len(best) or np.any(dist.min(1)>5):
        return None
    return best.tolist()


def assess(pred,truth):
    a,b,links = pred
    i,j = ids(a,truth[0]),ids(b,truth[1])
    if i is None or j is None:
        return 0,0,0
    want = tuple(j.index(k) if k in j else -1 for k in i)
    return 1,int(want==links),int(any(k>=0 and j[k] not in i for k in links))


def tune(records,truth,grid):
    def metric(cfg):
        result = np.array([assess(predict(row,cfg),y) for row,y in zip(records,truth)])
        return tuple(result.sum(0)[[1,0]])
    return max(grid,key=metric)


def develop(net):
    x,y = load(172000)
    r = neural(net,x)
    cfg = tune(r,y,[('net',d,c,0) for d in [.3,.5,.65,.8,.9] for c in [.2,.4,.6,.9,1.2,1.7,2.5]])
    col = tune(r,y,[('rgb',cfg[1],c,0) for c in [14,25,35,50,70,100]])
    banks = {m:traditional(x,m=='dual') for m in ['rule','dual']}
    def optimize(m):
        return tune(banks[m],y,[(m,d,c,s) for d in [10,16,20,25,30]
                    for c in [18,30,45,60,90] for s in [0,15,30]])
    def quality(p):
        return sum(assess(predict(a,p),t)[1] for a,t in zip(banks[p[0]],y))
    base = max(map(optimize,banks),key=quality)
    return dict(net=cfg,rgb=col,rule=base)


def evaluate(net,cfg,start):
    x,y = load(start)
    z = neural(net,x)
    inputs = dict(net=z,rgb=z,rule=traditional(x,cfg['rule'][0]=='dual'))
    report(inputs,y,cfg,start)


def report(inputs,y,cfg,start,prefix=''):
    stats,passes = {},{}
    with (ROOT/f'{prefix}{start}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','method','entry_xy','exit_xy','links','localized','correct','false_new'])
        for k,rec in inputs.items():
            rows = []
            for i,(row,t) in enumerate(zip(rec,y)):
                a,b,links = predict(row,cfg[k])
                score = assess((a,b,links),t)
                rows.append(score)
                writer.writerow([start+i,k,a.round(3).tolist(),b.round(3).tolist(),list(links),*score])
            loc,ok,wrong = np.array(rows).T
            passes[k] = ok
            born = y[:,1,4,0]>=0
            absent = ((y[:,0,:,0]>=0)&(y[:,1,:,0]<0)).any(1)
            stats[k] = dict(localized=int(loc.sum()),correct=int(ok.sum()),false_new=int(wrong.sum()),
                births_detected=int(loc[born].sum()),missing_pass=int(ok[absent].sum()),
                missing_n=int(absent.sum()),by_count=[int(ok[(y[:,0,:,0]>=0).sum(1)==j].sum()) for j in range(1,5)])
    for k,ok in passes.items():
        draws = np.random.default_rng(17).choice(passes['net']-ok,(10000,len(ok)))
        stats[k]['ci'] = np.percentile(draws.mean(1),[1.25,98.75]).tolist()
    (ROOT/f'{prefix}{start}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(start,{k:v['correct'] for k,v in stats.items()},flush=True)


if __name__=='__main__':
    model = restore()
    cfg = develop(model)
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(cfg)
    for s in (173000,174000):
        evaluate(model,cfg,s)
