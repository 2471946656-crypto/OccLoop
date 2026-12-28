"""Post hoc equal-sensor replay, retaining the original random draws."""
from b362 import np, ROOT, torch, restore, json, sensor, csv
from b36 import load,signals,decide,release,reliability,MODES,NAMES


def audit():
    torch.set_num_threads(2)
    experts,nets,cal = restore()
    results = {}
    with (ROOT/'control.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('seed mode truth trust method pred confidence matched'.split())
        for base in (1600000,1700000,1800000):
            z,x,y = load(base)
            modes = MODES if x.shape[1]==3 else ('ordinary',)
            report = {}
            for i,name in enumerate(modes):
                # Reverse sensor severity without changing trajectories or underlying draws.
                t,p = sensor(x[:,i],2,base,len(modes)==1)
                raw = signals((z[:,i],t,p),experts)
                pred,c,w = decide(raw,nets,cal['coeff'])
                label = y[i::len(modes)]
                keep = np.apply_along_axis(release,0,c)
                counts = ((pred!=label[:,None])&keep).sum(0)
                report[name] = dict(matched=dict(zip(NAMES,counts.tolist())),
                                    reliability=reliability(pred,w[:,1],label))
                for j,key in enumerate(NAMES):
                    out.writerows(zip(base+np.arange(len(label)),[name]*len(label),label,w[:,1],
                                      [key]*len(label),pred[:,j],c[:,j],keep[:,j].astype(int)))
                print(base,name,counts.tolist(),float(w[:,1].mean()))
            results[base] = report
    (ROOT/'control.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    audit()
