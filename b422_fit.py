"""Shared nonnegative path cost. Supervise exit permutations, marginalize latent paths."""
import json
import torch
from b422_bank import ROOT,TRAIN,CAL,np,P
from b41_dp import two

EXIT = np.repeat(P.argsort(1),36,axis=0)
FIRST = np.tile(np.repeat(P,6,axis=0),(6,1))
SECOND = np.tile(P,(36,1))
NAMES = ['acc_x','acc_y','linear_x','cubic_x','smooth_x','lane_agreement','chord_y',
         'speed_x','common_phase','peak_residual','drift_agreement']


def flatten(c):
    z = np.repeat(c[:,:10],4,axis=0)
    a = np.repeat(c[:,10],4,axis=0)
    b = c[:,11:].reshape(-1,3,2)
    valid = np.isfinite(z).all((1,2,3))&np.isfinite(a).all((1,2))&np.isfinite(b).all((1,2))
    return np.nan_to_num(z),np.nan_to_num(a),np.nan_to_num(b),valid


def costs(z,a,b):
    # Each candidate expressed in ingress order. No simulator geometry in the inputs.
    l,x,y,r = z[:,3,None],z[:,4,None],z[:,5][:,EXIT],z[:,6][:,EXIT]
    u,v = a[:,FIRST],b[:,SECOND]
    dt = .575
    prev,mid,nxt = (u-x)/dt,(v-u)/.25,(y-v)/dt
    acc = (((prev-10*(x-l))**2+(10*(r-y)-nxt)**2)*2/(dt+.1)
           +((mid-prev)**2+(nxt-mid)**2)*2/(dt+.25)).sum(2)
    # Linear fits from the two fully exposed tracks to the occlusion boundaries.
    v0 = ((z[:,:5]-z[:,:5].mean(1,keepdims=True))*np.arange(-2,3)[None,:,None,None]).sum(1)[:,None]
    v1 = ((z[:,5:]-z[:,5:].mean(1,keepdims=True))*np.arange(-2,3)[None,:,None,None]).sum(1)[:,EXIT]
    start = z[:,:5].mean(1)[:,None]+.4*v0
    end = z[:,5:].mean(1)[:,EXIT]-.4*v1
    chord = end-start
    def residual(obs,t,f,slope):
        guess = start+f*chord+slope*t*(1-t)*((1-t)*v0-t*v1)
        return obs-guess
    def norm(diff):
        return (diff**2).sum(2)
    lin0,lin1 = [residual(obs,t,t,0) for obs,t in ((u,.375),(v,.625))]
    cub0,cub1 = [residual(obs,t,t*t*(3-2*t),1) for obs,t in ((u,.375),(v,.625))]
    smo0,smo1 = [residual(obs,t,6*t**5-15*t**4+10*t**3,1) for obs,t in ((u,.375),(v,.625))]
    xx = chord[...,0]
    bias = (smo0[...,0]+smo1[...,0])/2
    phase = (xx*bias).sum(2)/(.01+(xx**2).sum(2))
    values = [acc[:,:,0],acc[:,:,1],(norm(lin0)+norm(lin1))[:,:,0],
              (norm(cub0)+norm(cub1))[:,:,0],(norm(smo0)+norm(smo1))[:,:,0],
              norm(lin0-lin1)[:,:,1],(norm(lin0)+norm(lin1))[:,:,1],
              (prev[:,:, :,0]**2+mid[:,:,:,0]**2+nxt[:,:,:,0]**2).sum(2),
              ((bias-phase[:,:,None]*xx)**2).sum(2),
              np.maximum(abs(smo0[...,0]),abs(smo1[...,0])).max(2)**2,
              norm(smo0-smo1)[:,:,0]]
    return np.stack(values,-1).reshape(len(z),6,36,-1).astype('f')


def bank(c):
    z,a,b,valid = flatten(c)
    chunks = [costs(z[i:i+128],a[i:i+128],b[i:i+128]) for i in range(0,len(z),128)]
    return np.concatenate(chunks),valid


def data(ids):
    xx,yy = [],[]
    for j in ids:
        with np.load(ROOT/f'dev{j:02d}.npz') as f:
            x,ok = bank(f['restored'])
            xx.append(x[ok])
            yy.append(np.repeat(f['truth'],4)[ok])
    return torch.from_numpy(np.concatenate(xx)),torch.LongTensor(np.concatenate(yy))


def logits(x,w):
    return torch.logsumexp(-(x@w),dim=2)


def fit():
    torch.set_num_threads(2)
    torch.manual_seed(422)
    x,y = data(TRAIN)
    a,b = data(CAL)
    scale = x.mean((0,1,2)).clamp_min(1e-6)
    x /= scale
    a /= scale
    theta = torch.zeros(len(NAMES),requires_grad=True)
    optim = torch.optim.Adam([theta],lr=.06)
    history = []
    for epoch in range(24):
        for batch in torch.randperm(len(x)).split(256):
            loss = torch.nn.functional.cross_entropy(logits(x[batch],theta.exp()),y[batch])
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            val = logits(a,theta.exp())
            history.append(dict(epoch=epoch+1,errors=int((val.argmax(1)!=b).sum()),
                                loss=float(torch.nn.functional.cross_entropy(val,b)),w=theta.exp().tolist()))
    best = min(history,key=lambda row:(row['errors'],row['loss']))
    print(best,flush=True)
    model = dict(columns=NAMES,scale=scale.tolist(),selected=best,history=history,train=len(y),cal=len(b))
    (ROOT/'weights.json').write_text(json.dumps(model,indent=2)+'\n')


if __name__=='__main__':
    fit()
