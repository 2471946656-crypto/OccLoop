"""Hold observations and release decisions fixed while testing a label-free order prior."""
import csv
import json
import numpy as np
from b07 import soft
from b12 import ROOT, P, read, labels, execute
from b12_policy import fuse


def evidence(data,log):
    ref,top,other = data
    seq = []
    for t in range(top.shape[1]):
        observed = fuse(ref[:,t],top[:,t],lambda idx:other[idx,t],log['query'][:,t])
        corrected = observed-10*log['forecast'][:,t]
        cost = ((corrected[:,P]-ref[:,t,None])**2).sum((-1,-2))
        seq.append(-cost/50.)
    return np.stack(seq,1)


def adapt(z):
    counts = np.zeros((len(z),6))
    priors = []
    for step in z.swapaxes(0,1):
        prior = counts+1
        priors.append(prior/prior.sum(1,keepdims=True))
        counts = .9*counts+soft(step)
    history = np.stack(priors,1)
    return (z+np.log(history)).argmax(2),history


def run():
    config = json.loads((ROOT/'config.json').read_text())
    start = 114000
    data = read(start)
    results = {}
    with (ROOT/'order.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['episode','branch','step','kind','query','release','truth','base',
                         'adapted','prior0','prior1','prior2','prior3','prior4','prior5'])
        for kind in ['rnn','step']:
            log = execute(data,kind,'qwr',config['params'][kind])
            z = evidence(data,log)
            # Preserve the streaming tie break when rescaling to likelihoods.
            plain = log['pred']
            np.testing.assert_allclose(np.take_along_axis(z,plain[...,None],axis=2)[...,0],
                                       z.max(2),rtol=0,atol=1e-10)
            updated,priors = adapt(z)
            y = labels(start)
            keep = log['release']
            for i,t in np.ndindex(y.shape):
                writer.writerow([i//2,i%2,t,kind,int(log['query'][i,t]),int(keep[i,t]),y[i,t],
                                 plain[i,t],updated[i,t],*priors[i,t].round(7)])
            stats = results[kind] = {}
            for b,name in enumerate(['control','multi']):
                block = stats[name] = {}
                for j,mode in enumerate(['uniform','same','same_to_uniform','uniform_to_same']):
                    ix = slice(60*j+b,60*(j+1),2)
                    group = block[mode] = {}
                    for k,p in [('plain',plain),('updated',updated),('lane',np.zeros_like(y))]:
                        group[k] = ((p[ix]!=y[ix])&keep[ix]).reshape(30,2,20).sum((0,2)).tolist()
                    d = (((plain[ix]!=y[ix])&keep[ix]).astype(int)-((updated[ix]!=y[ix])&keep[ix])).sum(1)
                    draws = np.random.default_rng(122).choice(d,(10000,len(d)))
                    group['ci'] = np.percentile(draws.mean(1)/32,[2.5,97.5]).tolist()
                    group['p_same'] = priors[ix,:,0].reshape(30,2,20).mean((0,2)).round(4).tolist()
            print(kind,stats['multi'])
    (ROOT/'order.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    run()
