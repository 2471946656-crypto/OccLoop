"""Matched-view comparison with saved spatial memory maps."""
from b15 import ROOT, load, scores, encode, P, rule, np, csv, json


def evaluate(start,extra=None):
    x,y = load(start)
    cfg = json.loads((ROOT/'config.json').read_text())
    predictions = dict(rule=rule(x,*cfg))
    maps = {}
    for name,mode in [('learned',[1,1]),('uniform',[0,0]),('entry',[1,0]),('exit',[0,1]),
                      ('disable_entry',[0,1]),('disable_exit',[1,0])]:
        key = 'learned' if name.startswith('disable') else name
        with np.load(ROOT/f'{key}.npz') as f:
            w = list(f.values())
        d,cache = encode(w,x[:,0],mode[0])
        query,c = encode(w,x[:,1],mode[1])
        predictions[name] = scores(d,query)[0].argmax(1)
        if name=='learned':
            maps.update(memory=d,write=cache[3],read=c[3])
    np.savez_compressed(ROOT/f'memory{start}.npz',**maps)
    if extra:
        predictions.update(extra(x))
    with (ROOT/f'{start}.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','truth',*predictions])
        writer.writerows(zip(range(start,start+len(y)),y,*predictions.values()))
    stats = {}
    idx = np.random.default_rng(15).integers(len(y),size=(10000,len(y)))
    for name,a in predictions.items():
        d = (a!=y).astype(int)-(predictions['learned']!=y)
        stats[name] = dict(errors=int((a!=y).sum()),part_errors=int((P[a]!=P[y]).sum()),
            ci=np.percentile(d[idx].mean(1),[1.25,98.75]).round(5).tolist())
    (ROOT/f'{start}.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(start,stats)


if __name__=='__main__':
    evaluate(153000)
