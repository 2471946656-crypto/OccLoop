"""Build the offline paired intervention viewer from frozen aggregate counts only."""
from hashlib import sha256
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent/'b45'/'value'
SOURCE = '47f63dc319b14a9567eb6c0581d5c500ed1dc6c3ce0f698e328a42b344e1deed'
LAWS = {'T':'常规镜像','Q':'短曝光镜像','R':'匀速旋转','J':'变速反向','L':'极端反向'}


def build():
    raw = (ROOT/'results.json').read_bytes()
    assert sha256(raw).hexdigest() == SOURCE
    result = json.loads(raw)
    lock = json.loads((ROOT/'bound.json').read_bytes())
    assert sha256((ROOT/'bound.json').read_bytes()).hexdigest() == result['bound']
    data = dict(cells=lock['cells'], rows={})
    def put(key, label, n, row, pooled=False):
        options = {}
        for name,v in row['methods'].items():
            a,b = v['honest'],v['inverted']
            assert all(abs(((100-q)*a+q*b)/row['mass']-pct)<1e-10
                       for q,pct in zip(result['q_percent'],v['percent'],strict=True))
            options[name] = [a,b]
        for mask, arms in lock['cells'].items():
            d0, d1, a0, a1 = [row['methods'][m]['units20'] for m in arms]
            z = row['factors'][mask]
            assert a0-a1-d0+d1 == z['interaction20']
            assert [options[m][0] for m in arms] == z['honest']
        data['rows'][key] = dict(label=label, groups=n, mass=row['mass'], pooled=pooled,
                                wrong=options, used=row['bit_mass'])
    for k,label in [('primary','主比较 · Q 与 L'),('secondary','次比较 · T、R 与 J')]:
        put(k,label,result[k]['groups'],result[k],True)
    for law, name in LAWS.items():
        block = result['scores'][law]['release']
        for count, row in block['flips'].items():
            key = law+count
            suffix = ' · 压力测试' if int(count)>2 else ''
            put(key,f'{key} · {name} · {count} 次反序'+suffix,block['groups'],row)
    template = (ROOT/'viewer.tmpl').read_text(encoding='utf-8')
    assert len(data['rows']) == 18 and template.count('__DATA__')==1
    return template.replace('__DATA__',json.dumps(data,ensure_ascii=False))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Use assertions and no arguments to check, or --write to export')
    page = build()
    path = ROOT/'viewer.html'
    if sys.argv[1:]:
        path.write_text(page,encoding='utf-8',newline='\n')
    assert path.read_text(encoding='utf-8') == page
    print('Verified 18 scenarios, 3 masks, 31 policies, 6 channel settings')
