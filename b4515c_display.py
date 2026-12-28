"""Build the self-contained sensitivity page and a tidy table from frozen counts."""
from pathlib import Path
import csv
import json
from hashlib import sha256

ROOT = Path(__file__).resolve().parent / 'b45' / 'local'
LABELS = dict(split='先检查分歧再用局部方向', peak='原峰值法', local='直接用局部方向',
              split_net='先检查分歧再用全程方向', guard_dp='有保护的残差校正', direct='直接校正残差',
              anchor='其余三次符号未知的 DP', ignore='忽略答复的原 DP', profile='推测一次反序的 DP',
              root_split='平方根测量和局部分歧', median_split='中位数测量和局部分歧',
              root_peak='平方根测量和全程方向', root_anchor='平方根测量和未知符号 DP',
              dp32='32 路传统 DP 投票', dp28='28 路拟合 DP 投票')


def build():
    score = (ROOT / 'results.json').read_bytes()
    x = json.loads(score)
    check = json.loads((ROOT / 'branches.json').read_bytes())
    source = sha256(score).hexdigest()
    assert check['source'] == source and list(LABELS) == x['methods']
    data = dict(sha256=source, groups={}, labels=LABELS)
    for key, z in check['rows'].items():
        block = x['scores']['L']['release']['flips']['1'] if key == 'L_1' else x['endpoints'][key]
        counts = []
        for name, row in block['methods'].items():
            assert row['units20'] == z['units20'][name]
            counts.append([name, row['honest'], row['inverted']])
        assert block['n'] == z['n']
        comparison = {k: v['all'] for k, v in z['comparisons'].items()}
        data['groups'][key] = dict(n=z['n'], counts=counts, compare=comparison)
    template = (ROOT / 'sensitivity.tmpl').read_text(encoding='utf-8')
    assert template.count('__STORED_DATA__') == 1
    html = template.replace('__STORED_DATA__', json.dumps(data, ensure_ascii=False))
    (ROOT / 'sensitivity.html').write_text(html, encoding='utf-8', newline='\n')

    with (ROOT / 'errors.csv').open('w', encoding='utf-8', newline='') as f:
        csv_out = csv.writer(f, lineterminator='\n')
        csv_out.writerow(['law', 'cohort', 'reversals', 'decisions', 'method', 'honest_wrong',
                          'inverted_wrong', 'reply_changes', 'expected_wrong_at_5pct',
                          *[f'error_percent_at_q{q}' for q in x['q_percent']]])
        for law, tables in x['scores'].items():
            for cohort, subset in tables.items():
                for flips, stat in subset['flips'].items():
                    for name, row in stat['methods'].items():
                        csv_out.writerow([law, cohort, flips, stat['n'], name, row['honest'],
                                          row['inverted'], row['changed'], row['units20']/20,
                                          *row['percent']])


if __name__ == '__main__':
    build()
