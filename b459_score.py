"""No per-trajectory tuning. All fault sites, two fixed 3-shot times and a 5-shot control."""
import json
import math
import numpy as np
from b456_clearance import decode
from b457_policy import predict
from b457_grid import METHODS
from b459_grid import ROOT, LAWS, POLICY, MODE, TICKS, GRID, BLOCKS, file, V, D, EPS, P


def scenarios(obs,ids):
    x = np.repeat(obs[:,None,0,ids],len(ids)-1,axis=1)
    for j in range(1,len(ids)-1):
        x[:,j,j] = obs[:,1,ids[j]]
    return x


def evaluate(obs,actual,truth,policy):
    times = GRID[POLICY[policy]]
    indices = np.searchsorted(TICKS,POLICY[policy])
    x = scenarios(obs,indices)
    size,reps = x.shape[:2]
    z = x.reshape(-1,len(times),3,2)
    names = list(METHODS) if policy!='old' else ['conditional']
    pred = np.full((len(z),len(names)),-1,'i1')
    status = np.zeros(len(z),'i1')
    majority = np.zeros(len(z),bool)
    if policy!='old':
        for k in range(0,len(z),48):
            part = slice(k,k+48)
            results,voted,_ = predict(z[part],times)
            pred[part,:-1] = results[:,:-1]
            majority[part] = voted
    for j,sets in enumerate(z):
        answer = decode(sets,times,V,D,EPS,1,rule=MODE[policy] or 'bounded')
        code = answer['status']
        if code=='conditional':
            pred[j,-1] = np.flatnonzero((P==answer['exit_to_entry']).all(1))[0]
        else:
            status[j] = {'insufficient_schedule':1,'premises_inconsistent':2}[code]
    # Evaluation starts here. For valid references boundary order is unambiguous within EPS.
    clean = np.repeat(actual[:,indices],reps,axis=0)
    err = np.linalg.norm(z[:,:,None]-clean[:,:,P],axis=-1).max(3).min(2)
    fits = err<=EPS
    premise = fits[:,0]&fits[:,-1]&(np.sum(~fits[:,1:-1],axis=1)<=1)
    fail = (pred!=np.repeat(truth,reps)[:,None])|(pred<0)
    return dict(methods=np.array(names),times=times,pred=pred.reshape(size,reps,-1),
                fail=fail.reshape(size,reps,-1),status=status.reshape(size,reps),
                majority=majority.reshape(size,reps),premise=premise.reshape(size,reps),
                residual=err.reshape(size,reps,-1))


def report(row,keep):
    ok = row['premise'][keep]
    state = row['status'][keep]
    result = dict(carriers=len(ok),events=int(ok.size),premise=int(ok.sum()),
                  timing_rejected=int((state==1).sum()),measurement_rejected=int((state==2).sum()))
    for k,name in enumerate(row['methods']):
        wrong = row['fail'][keep,:,k]
        gave = row['pred'][keep,:,k]>=0
        result[str(name)] = dict(any_failure=int(wrong.any(1).sum()),
                         failures=int(wrong.sum()),clean_failure=int(wrong[:,0].sum()),
                         failures_per_position=wrong.sum(0).tolist(),abstain=int((~gave).sum()),
                         wrong_returned=int((wrong&gave).sum()),wrong_premise=int((wrong&gave&ok).sum()),
                         failures_premise=int((wrong&ok).sum()))
    return result


def sign(a,b):
    # A is the comparator and B the method tested.
    gains = int((a&~b).sum())
    losses = int((~a&b).sum())
    n = gains+losses
    p = min(1.,sum(math.comb(n,k) for k in range(min(gains,losses)+1))*2./(2**n))
    return dict(n=len(a),improved=gains,harmed=losses,p=p)


def run():
    out = {}
    tests = dict(timing={},decoder={})
    for law in LAWS:
        batches = []
        for j in range(BLOCKS):
            with np.load(file(law,j)) as f:
                batches.append([f[k] for k in ('restored','actual','truth','keep','seed')])
        obs,actual,truth,keep,seed = [np.concatenate(a) for a in zip(*batches)]
        assert len(keep)==240 and keep.sum()==216
        tables = {}
        storage = dict(label=truth,keep=keep,seed=seed)
        out[law] = dict(missing_reference=int((truth<0).sum()))
        for policy in POLICY:
            result = evaluate(obs,actual,truth,policy)
            tables[policy] = result
            storage.update({policy+'_'+key:value for key,value in result.items()})
            out[law][policy] = dict(released=report(result,keep),all=report(result,np.ones_like(keep)))
            print(law,policy,out[law][policy]['released']['conditional'],flush=True)
        np.savez_compressed(ROOT/(law+'.npz'),**storage)
        def any_fail(name,method):
            data = tables[name]
            j = list(data['methods']).index(method)
            return data['fail'][keep,:,j].any(1)
        if law!='U':
            new = any_fail('new','vote')
            tests['timing'][law] = sign(any_fail('spread','vote'),new)
            tests['decoder'][law] = sign(any_fail('new','trim_dp'),new)
        a,b = any_fail('old','conditional'),any_fail('new','conditional')
        out[law]['conditional_only_old_failed'] = int((a&~b).sum())
        out[law]['conditional_only_new_failed'] = int((b&~a).sum())
    for rows in tests.values():
        lower = 0.
        for k,row in enumerate(sorted(rows.values(),key=lambda x:x['p'])):
            lower = max(lower,min(1.,row['p']*(len(rows)-k)))
            row['holm'] = lower
    out['tests'] = tests
    (ROOT/'results.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    run()
