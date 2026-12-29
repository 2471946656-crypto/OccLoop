"""B45.15j development-stage robustness check across every separately fitted uniform score."""
from pathlib import Path
import io,csv,json,math
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'centering'


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    reference=json.loads((ROOT/'results.json').read_bytes())
    controllers=reference['controllers']
    with np.load(ROOT/'design.npz') as f:
        keep=f['keep']
    n=int(keep.sum())
    assert n==648 and len(reference['flat'])==43
    family=2*2*43
    radius=math.sqrt(2*math.log(family/.05)/n)
    lines=[['population','ramp','flat','groups','opportunities','ramp_missed','flat_missed',
            'mean_gain_pp','simultaneous_lower_pp']]
    for name,keys in [('FD',('F','D')),('T',('FT','DT'))]:
        ramp=0
        flat=0
        for target,k in enumerate(keys,start=1):
            with np.load(ROOT/(k+'_potential.npz')) as d:
                a=d['choices'][keep]!=target
                b=d['uniform'][keep]!=target
            s=reference['conditions'][k]['release']
            np.testing.assert_array_equal(n-a.sum(0),s['hits'][:-1])
            np.testing.assert_array_equal(n-b.sum(0),s['retrained'])
            ramp=ramp+a.astype(int)
            flat=flat+b.astype(int)
        for policy in ['center16','fisher16']:
            c=ramp[:,controllers.index(policy)]
            compare=(flat-c[:,None])/2
            assert (abs(compare)<=1).all()
            gain=compare.mean(0)
            for j,f in enumerate(reference['flat']):
                lines.append([name,policy,f,n,2*n,int(c.sum()),int(flat[:,j].sum()),
                              '%.10f'%(100*gain[j]),'%.10f'%(100*(gain[j]-radius))])
            print(name,policy,'smallest gain, simultaneous lower bound (pp)',
                  100*gain.min(),100*(gain.min()-radius))
    assert len(lines)==1+family
    out=io.StringIO(newline='')
    csv.writer(out,lineterminator='\n').writerows(lines)
    data=out.getvalue().encode('utf8')
    path=ROOT/'flat.csv'
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)


if __name__=='__main__':
    main()
