"""B45.13 supplemental single-reversal scoring. Separate tests and fresh seeds."""
import argparse
import json
import numpy as np
from b4513_grid import CASES,ERROR,bank,shards,save,npz,digest
from b4513_guard_bank import MAIN,ROOT,LAWS,path,count
from b4513_data import block,PICK,available
from b4513_motion import FEATURES,candidates,exit_mask
from b4513_rank import (GRID,choose,decision,cost,rank,EXIT,RIDGE)
from b4513_profiles import EXTRA,profile_features
from b4513_score import paired,binomial_upper,SETS

GAMMA = (1.,10.,100.,1000.,None)
METHODS = ['legacy','old_dp','old_full_dp','old_rank','old_full_rank',
           'classic','profile_dp','profile_rank']
METRICS = [('profile_vs_classic','classic','profile_dp'),
           ('rank_vs_profile','profile_dp','profile_rank'),
           ('rank_vs_classic','classic','profile_rank'),
           ('profile_vs_old','old_full_dp','profile_dp'),
           ('rank_vs_old','old_full_rank','profile_rank')]


def combined(chunks):
    return {k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}


def files(split,law):
    if split!='test' and law in 'RB':
        return [bank(split,law,j) for j in shards(split,law)]
    return [path(split,law,j) for j in range(count(split,law))]


def build(f):
    a = block(f)
    x = f['restored'][:,PICK].reshape(-1,9,2,2)
    a['extra'],a['scale'] = profile_features(x,a['order'],a['cuts'])
    return a


def read(split,law):
    chunks = []
    for name in files(split,law):
        with np.load(name) as f:
            chunks.append(build(f))
    return combined(chunks)


def development(split):
    if split not in ('fit','select'):
        raise ValueError('Test banks excluded from development')
    return combined([read(split,law) for law in 'RBS'])


def learn(a):
    admissible = candidates(a['cuts'],'clear')
    positive = admissible&a['intended']
    negative = admissible&(EXIT!=a['truth'][:,None])
    good = np.flatnonzero(positive.any(1)&negative.any(1))
    matrix,weight = [],[]
    for i in good:
        score = np.column_stack([a['features'][i],a['extra'][i]])
        d = score[negative[i]][:,None]-score[positive[i]][None]
        matrix.append(d.reshape(-1,score.shape[1]))
        weight.extend([1./len(matrix[-1])]*len(matrix[-1]))
    x,w = np.concatenate(matrix),np.array(weight)/len(good)
    scale = np.maximum(1.e-10,np.sqrt(w@np.square(x)))
    x /= scale
    beta = np.zeros(x.shape[1])
    def loss(b):
        return float(w@np.logaddexp(0,-x@b)+.5*RIDGE*(b@b))
    for step in range(80):
        q = np.exp(-np.logaddexp(0,x@beta))
        g = RIDGE*beta-x.T@(w*q)
        if abs(g).max()<1.e-10:
            break
        h = RIDGE*np.eye(len(g))+x.T@((w*q*(1-q))[:,None]*x)
        d = np.linalg.solve(h,g)
        rate = 1.
        while loss(beta-rate*d)>loss(beta)-1.e-4*rate*(g@d) and rate>1.e-8:
            rate *= .5
        beta -= rate*d
    if not np.isfinite(beta).all() or abs(g).max()>1.e-7:
        raise ArithmeticError('Convergence failure')
    return dict(beta=beta.tolist(),scale=scale.tolist(),coefficient=(beta/scale).tolist(),
                ridge=RIDGE,loss=loss(beta),gradient_max=float(abs(g).max()),
                iterations=step+1,inputs=len(good),pairs=len(x))


def augmented(a,options):
    k,profile,gamma = options
    energy = cost(a['features'],GRID[k])
    if not profile:
        return energy
    term = a['scale'][:,None]*a['extra'][:,:,profile]
    return term if gamma is None else energy+gamma*term


def select_cost(a,old):
    ok = candidates(a['cuts'],'clear')
    fallback = rank(a,old)[0]['dp_speed']
    # 18 ordinary costs, 18 x 2 x 4 finite augmentations and 2 pure profiles.
    options = [(i,0,0.) for i in range(len(GRID))]
    options.extend((i,q,weight) for i in range(len(GRID))
                   for q in (1,2) for weight in GAMMA if weight is not None)
    options.extend((0,q,None) for q in (1,2))
    counts = []
    for config in options:
        route = choose(augmented(a,config),ok)
        answer = decision(route,fallback)
        failed = ((answer!=a['truth'])|(a['truth']<0)).reshape(-1,7)
        counts.append([int(failed.sum()),int(failed.any(1).sum())])
    def best(n):
        i = min(range(n),key=lambda j:(*counts[j],j))
        return dict(index=i,options=options[i],errors=counts[i])
    return dict(classic=best(len(GRID)),profile_dp=best(len(options)),
                grid=GRID,options=options,counts=counts)


def energy(a,model):
    v = np.asarray(model['ranker']['coefficient'])
    m = len(FEATURES)
    return a['features']@v[:m]+a['extra']@v[m:]


def fit():
    old = json.loads((MAIN/'model.json').read_text())
    learned = learn(development('fit'))
    choice = select_cost(development('select'),old)
    inputs = [MAIN/'model.json',ROOT/'design.npz']
    for s in ('fit','select'):
        for law in 'RBS':
            inputs.extend(files(s,law))
    model = dict(ranker=learned,features=FEATURES+EXTRA,selection=choice,
                 sha256={f.relative_to(MAIN).as_posix():digest(f) for f in inputs})
    save(ROOT/'model.json',model)
    print('selection',choice['classic'],choice['profile_dp'],'pairs',learned['pairs'])


def decisions(a,model,old):
    original,_ = rank(a,old)
    answers = [original[key] for key in ('trim_dp','dp_clear','matched_full','rank_clear','rank_full')]
    protected = candidates(a['cuts'],'clear')
    hard = candidates(a['cuts'],'full')
    routes = []
    for tag in ('classic','profile_dp','profile_rank'):
        table = energy(a,model) if tag=='profile_rank' else augmented(a,model['selection'][tag]['options'])
        col = choose(table,protected)
        routes.append(col)
        answers.append(decision(col,original['dp_speed']))
    ok = available(a)
    data = dict(**a,answers=np.column_stack(answers),routes=np.column_stack(routes),
                masks=np.column_stack([exit_mask(v,ok) for v in (protected,hard)]))
    return {key:x.reshape(-1,7,*x.shape[1:]) for key,x in data.items()}


def audit_set(data,idx,cols,law):
    y = data['truth'][idx][:,cols]
    quality = (available(data)&~data['lost']&~data['tied']&
               (data['max_error']<=ERROR)&data['intended'].any(2))[idx][:,cols]
    limits = data['limits'][idx][:,cols]
    initial = dict(groups=len(y),n=int(y.size),invalid_input=int((~quality).sum()),
                   max_error=float(np.nanmax(data['max_error'][idx][:,cols])))
    for k,tag in enumerate(('clear','full')):
        z = data['masks'][idx][:,cols,k]
        ref = data['reference'][idx][:,cols]
        ok = candidates(data['cuts'][idx][:,cols],tag)
        premise = quality&limits[:,:,:2 if k==0 else 5].all(2)
        bad = ((z==1)|(z==2))&(z!=y+1)&(y>=0)
        removed = ((z==0)|bad)&(y>=0)
        affected = int(removed.any(1).sum())
        initial[tag] = dict(correct=int(((z==y+1)&(y>=0)).sum()),wrong=int(bad.sum()),
                            empty=int((z==0).sum()),ambiguous=int((z==3).sum()),
                            missing=int((z==4).sum()),false_exclusions=int(removed.sum()),
                            false_by_case=removed.sum(0).tolist(),groups_lost=affected,
                            wrong_by_case=bad.sum(0).tolist(),eligible=int(premise.sum()),
                            true_paths=int(ref.sum()),lost_paths=int((ref&~ok).sum()),
                            true_valid_paths=int((ref&premise[:,:,None]).sum()),
                            lost_valid_paths=int((ref&~ok&premise[:,:,None]).sum()),
                            upper_rate=binomial_upper(affected,len(y),.05 if law=='L' else .05/6))
    return initial


def metrics(d,law):
    failed = (d['answers']!=d['truth'][:,:,None])|(d['truth'][:,:,None]<0)
    sets = {}
    for name,idx in [('release',d['keep'][:,0]),('all',np.ones(len(failed),bool))]:
        table = {}
        for tag,cols in SETS.items():
            a = audit_set(d,idx,cols,law)
            e = failed[idx][:,cols]
            assert e.shape[2]==len(METHODS)
            a['methods'] = {m:dict(errors=int(e[:,:,k].sum()),affected=int(e[:,:,k].any(1).sum()),
                                  by_case=e[:,:,k].sum(0).tolist(),
                                  missing=int((d['answers'][idx][:,cols,k]<0).sum()))
                            for k,m in enumerate(METHODS)}
            table[tag] = a
        sets[name] = table
    return sets,failed[d['keep'][:,0]]


def test():
    old = json.loads((MAIN/'model.json').read_text())
    model = json.loads((ROOT/'model.json').read_text())
    for file,checksum in model['sha256'].items():
        if digest(MAIN/file)!=checksum:
            raise ValueError('Development data changed',file)
    scores,errors = {},{}
    for law in LAWS:
        data = decisions(read('test',law),model,old)
        npz(ROOT/f'{law}.npz',**data)
        scores[law],errors[law] = metrics(data,law)
        x = scores[law]['release']['primary']
        print(law,[r['errors'] for r in x['methods'].values()],x['full']['false_exclusions'],flush=True)
        del data
    compare = {}
    for i,(label,laws) in enumerate([('shock','SJ'),('nominal','RBUX'),('boundary','L'),
                                     ('known_shock','S'),('new_shock','J')]):
        err = np.stack([errors[law] for law in laws])
        compare[label] = {}
        for j,(subset,cols) in enumerate(SETS.items()):
            q = err[:,:,cols,:]
            compare[label][subset] = {
                key:paired(q[:,:,:,METHODS.index(base)],q[:,:,:,METHODS.index(tag)],[451314,i,j,k])
                for k,(key,base,tag) in enumerate(METRICS)}
    safety = {}
    for law in LAWS[:-1]:
        t = scores[law]['release']['seven']
        z = t['clear']
        safety[law] = (t['invalid_input']==0 and z['eligible']==t['n'] and z['false_exclusions']==0
                       and z['lost_valid_paths']==0 and z['upper_rate']<.01)
    gates = {}
    for key in ('profile_vs_classic','rank_vs_profile'):
        m = compare['shock']['primary'][key]
        change = compare['nominal']['primary'][
            'rank_vs_classic' if key=='rank_vs_profile' else key]['delta_points']
        passed = m['net']>0 and m['p']<.025
        gates[key] = dict(shock_pass=passed,nominal_loss_points=-change,nominal_pass=change>=-.10,
                          all_pass=passed and change>=-.10 and all(safety.values()))
    save(ROOT/'results.json',dict(model=digest(ROOT/'model.json'),methods=METHODS,
         cases=CASES,subsets=SETS,profile_features=EXTRA,score=scores,paired=compare,
         safety=safety,gates=gates))
    print(gates,safety)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task',choices=('fit','test'))
    args = parser.parse_args()
    (fit if args.task=='fit' else test)()
