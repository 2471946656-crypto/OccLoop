"""Hold detector, geometry, rule and learned weights fixed on non-aligned textures."""
from b16_scene import render,sys
from b16_eval import *


def score():
    x,c,v,y,e = data(165000)
    good = v&(e.max((1,2))<=5)
    z = invariant(x)
    w = weights('select')
    d = dict(net=predict(z,w)[0],no_write=predict(z,w,(0,1))[0],
             masked=classic(x,1,0,0),classic=classic(x,*json.loads((ROOT/'config.json').read_text())))
    with (ROOT/'165000.csv').open('w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','truth','located','max_px',*d])
        out.writerows(zip(range(165000,165000+len(y)),y,good.astype(int),e.max((1,2)),*d.values()))
    stats = dict(localized=int(good.sum()),n=len(y))
    for k,a in d.items():
        bad = (a!=y)|~good
        delta = bad.astype(int)-((d['net']!=y)|~good)
        draw = np.random.default_rng(16).choice(delta,(10000,len(y)))
        stats[k] = dict(errors=int(bad.sum()),ci=np.percentile(draw.mean(1),[.625,99.375]).tolist())
    (ROOT/'165000.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    render(165000,500,Path(sys.argv[1]) if len(sys.argv)>1 else None)
    score()
