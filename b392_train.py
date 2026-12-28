"""Conservative two-shot scheduler with counterfactual correction and damage targets."""
from b39_train import ROOT,load,TRAIN,np,actions,features,train,torch,dp,json
from b39_dp import CAL


def outcomes(ids,rep=0):
    plans,ref,_ = actions(2)
    z,x,y,seed = load(ids,rep)
    f = features(z[:,:5],x[:,plans[0][0]],plans[0][0])[1]
    err = np.column_stack([dp(z,x,p).argmin(1)!=y for p in plans])
    return f,err,seed


def stump():
    f,err,_ = outcomes(CAL)
    rows = []
    # Best single split and constant continuation per side on calibration.
    for i in range(37,f.shape[1]):
        for t in np.quantile(f[:,i],np.arange(.1,1,.1)):
            left = f[:,i]<=t
            a,b = [err[v].sum(0) for v in (left,~left)]
            rows.append((int(a.min()+b.min()),i,float(t),int(a.argmin()),int(b.argmin())))
    best = min(rows)
    (ROOT/'stump.json').write_text(json.dumps(best)+'\n')
    print(best,flush=True)


def conservative(nets,f,ref):
    with torch.no_grad():
        probabilities = np.stack([net(torch.Tensor(f)).sigmoid().numpy() for net in nets])
    p,q = np.split(probabilities,2,axis=-1)
    gains = p-q
    bound = gains.mean(0)-gains.std(0)
    bound[:,ref] = 0
    chosen = np.where(bound.max(1)>.025,bound.argmax(1),ref)
    return chosen,probabilities


if __name__=='__main__':
    torch.set_num_threads(2)
    stump()
    plans,ref,_ = actions(2)
    f,err,seed = map(np.concatenate,zip(*[outcomes(TRAIN,i) for i in range(3)]))
    base = err[:,ref,None]
    target = np.column_stack([base&~err,~base&err])
    np.savez_compressed(ROOT/'gain_train.npz',features=f,errors=err,target=target,seeds=seed)
    nets = [train(f,target,s) for s in (390,391,392)]
    torch.save([m.state_dict() for m in nets],ROOT/'gain.pt')
