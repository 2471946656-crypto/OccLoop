"""Export one offline view from published B45.15d aggregates. Standard library only."""
from hashlib import sha256
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent / 'b45' / 'gain'
NAMES = dict(gate='完整模型', static='去掉回复分支特征', branches='仅回复分支特征',
             responsive='只要回复可能改变结果就采信', mixed='再要求测速方向不全相同',
             split='有分歧时优先局部方向', peak='全程方向优先', local='局部方向优先',
             split_net='有分歧时优先全程方向', guard_dp='有保护的残差校正',
             direct='直接校正残差', anchor='允许其余方向翻转的 DP', ignore='原 DP',
             profile='推测一次反序的 DP', root_split='平方根测量与局部分歧',
             median_split='中位数测量与局部分歧', root_peak='平方根测量与全程方向',
             root_anchor='平方根测量与未知符号 DP', dp32='32 路传统 DP 投票',
             dp28='28 路拟合 DP 投票')
LAWS = dict(T='常规镜像', Q='短曝光镜像', R='匀速旋转', J='变速反向', L='极端反向')


def build():
    raw = (ROOT/'results.json').read_bytes()
    score = json.loads(raw)
    check = json.loads((ROOT/'decomposition.json').read_bytes())
    assert check['score'] == sha256(raw).hexdigest() and list(NAMES) == score['methods']
    data = dict(names=NAMES, rows={}, sha256=check['score'])
    def insert(k, label, table, diag, pooled=False):
        pct = {method: v['percent'][2] for method, v in table['methods'].items()}
        assert all(abs(pct[name]-5*v['units20']/table['mass']) < 1e-10
                   for name,v in table['methods'].items())
        assert abs(pct['static']-pct['gate']-diag['gate_vs_static_points']) < 1e-10
        for key, v in diag['parts'].items():
            assert abs(v['total']-table['forecasts'][key]['brier']) < 1e-10
        a = diag['gate']
        assert a['mass'] == table['admitted']['gate']
        data['rows'][k] = dict(label=label, pct=pct, groups=table['groups'], pooled=pooled,
                               n=table['mass'], adopted=a['mass'], actual=a.get('rate_percent'),
                               prediction=a.get('predicted_percent'), parts=diag['parts'],
                               branches=diag.get('branches', {}).get('accepted'))
    insert('primary', '主比较 · 未参与拟合的 Q 和 L', score['primary'], check['primary'], True)
    insert('secondary', '次比较 · 参与拟合的 T、R、J 的新组', score['secondary'], check['secondary'], True)
    for code, label in LAWS.items():
        for s, table in score['scores'][code]['release']['flips'].items():
            name = code+s
            suffix = ' · 压力测试' if int(s) >= 3 else ''
            insert(name, f'{name} · {label} · {s} 次反序'+suffix, table, check['by_count'][name])
    assert len(data['rows']) == 18
    template = (ROOT/'diagnostic.tmpl').read_text(encoding='utf-8')
    assert template.count('__REPORT__') == 1
    return template.replace('__REPORT__', json.dumps(data, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--write']):
        raise RuntimeError('Use assertions, no arguments to verify, or --write to export')
    doc = build()
    path = ROOT/'diagnostic.html'
    if sys.argv[1:]:
        path.write_text(doc, encoding='utf-8', newline='\n')
    assert path.read_text(encoding='utf-8') == doc
    print('Verified 18 views, 20 methods and all forecast components')
