"""Replay the chronological interface. Select released counterexamples in fixed order."""
import argparse
from base64 import b64encode
from itertools import product
import numpy as np
from b4518_core import dump, save, load, same
from b4519_witness import true_link
from b4519_view import png, Audit, STYLE
from b4519c_examples import packet
from b4519d_policy import HEADS
from b4519e_design import verify, HERE, CASE, ROWS, LAWS, SHARDS, paths, CLOCKS, ADDED
from b4519e_live import replay


def check(raw, out, row, method):
    k = int(out['added_times'][row, ADDED.index(method)])
    inp = packet(raw, out, row, k)
    prefix = {s:(v if s == 'hom' else v[:6]) for s, v in inp.items()}
    result = replay(prefix, 0, method)
    assert 'answer' not in result and result['clock'] == CLOCKS[k]
    same(result['residual_urad'], out['residual'][row])
    assert result['cell'] == out['cell'][row] and result['z_late'] == out['timings'][row, 3]
    for bit in (0, 1):
        full = replay(inp, bit, method)
        for key, value in result.items():
            assert value == full[key]
        info = full['answer']
        assert info['query_seconds'] == inp['times'][5+out['address'][row, k]]
        assert sum(1 << x for x in info['retained']) == out['mask'][row, k]
        assert info['alarm'] == out['alarm'][row, k]
        same([info['forced'][s] for s in HEADS], out['joint'][row, k, :, bit])
        np.testing.assert_allclose([info['log_ratios'][s] for s in HEADS[1:]],
                                   out['ratio'][row, k, :, bit], rtol=0., atol=1.e-7)
    return dict(result, state_bytes=full['state_bytes'])


def example(tag, raw, out, row, j, law, b, truth):
    info = check(raw, out, row, 'Shield')
    i, rig, mode, arm, l, r, w = map(int, CASE[:, row])
    copies = []
    readings = []
    for k in range(2):
        sample = packet(raw, out, row, k)
        path = HERE/f'{tag}_{CLOCKS[k]}.npz'
        if not path.exists():
            save(path, **sample)
        stored = load(path)
        assert set(stored) == set(sample)
        for key, value in stored.items():
            same(value, sample[key])
        copies.append(stored)
        query = int(out['address'][row, k])
        reply = int(mode == 1 and raw['flip'][i] == query+1)
        ans = out['joint'][row, k, -1]
        readings.append(dict(query_seconds=float(sample['times'][5+query]), reply=reply,
                             correct_bit_pick=int(ans[reply]), inverted_bit_pick=int(ans[1-reply]),
                             mask=int(out['mask'][row, k])))
    for key in copies[0]:
        x, y = [a[key] for a in copies]
        idx = list(range(6))+[7, 8]
        same(x if key == 'hom' else x[idx], y if key == 'hom' else y[idx])
    return dict(shard=j, law=law, row=int(row), seed=int(raw['seed'][i]), block=b,
                source=('OO', 'PP', 'OP', 'PO')[2*b+arm], rig=rig, mode=mode,
                left='abde'[l], right='abde'[r], world=w, label=int(truth[row]), readings=readings,
                a6=CLOCKS[out['timings'][row, 5]], pair=CLOCKS[out['added_times'][row, 3]], **info)


def display(cases):
    titles = dict(avoided='保留晚拍，避开旧策略的错认', rescued='提前后找回了原来的工件',
                  damaged='提前破坏了原本正确的判断', missed='保持晚拍却错过纠正机会',
                  pairwin='几何规则选对，模型选错', pairloss='模型选对，几何规则选错')
    page = ['<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            '<title>OccLoop · 第七对图的取舍</title><style>', STYLE,
            '.row{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem}',
            '.pair{display:grid;grid-template-columns:1fr 1fr;gap:2px}',
            '.pick{border-bottom:3px solid #128478} .wrong{color:#a43a19}',
            '</style><body><header><b>OCCLOOP　/　B45.19e</b><h1>同一条轨迹，换一个补拍时刻</h1>',
            '<p>在线系统只会执行带绿线的一种选择。这里把另一次仿真并排放回，展示保持同一回复噪声时会怎样。',
            '案例按文件顺序取首个符合条件的放行行，标题采用上报正确时的结果。每格左、右各一台相机。</p></header>']
    frames = []
    def image(pair, title, chosen=False):
        parts = [f'<figure class="{"pick" if chosen else "other"}"><div class="pair">']
        for eye, gray in zip(['左', '右'], pair, strict=True):
            frames.append(gray)
            data = b64encode(png(gray)).decode('ascii')
            parts.append(f'<div class="sensor"><img alt="{title} · {eye}相机" '
                         f'src="data:image/png;base64,{data}"></div>')
        return ''.join(parts)+f'</div><figcaption>{title}</figcaption></figure>'
    for tag, info in cases.items():
        shots = [load(HERE/f'{tag}_{clock}.npz')['gray'] for clock in CLOCKS[:2]]
        label = info['label']
        g = info['residual_urad'][0]/1000
        page.extend(['<article>', f'<small>{info["law"]} · 组 {info["seed"]} · 行 {info["row"]}</small>',
                     f'<h2>{titles[tag]}</h2><p>目标身份 {label}。双目相容所需改动 {g:.3f} 毫弧度。'
                     f'旧 A6 选 {info["a6"]}，几何 Pair 选 {info["pair"]}，Shield 选 {info["clock"]}。</p>',
                     '<div class="row">', image(shots[0][4], '入口 · 0 秒'),
                     image(shots[0][5], '作决定 · 0.375 秒'), '</div><div class="row">'])
        for k, item in enumerate(info['readings']):
            first, other = item['correct_bit_pick'], item['inverted_bit_pick']
            status = '错' if first != label else '对'
            title = f'{[0.75, 1.25][k]} 秒 · 选 {first}（{status}），回复反转选 {other}'
            page.append(image(shots[k][6], title, CLOCKS[k] == info['clock']))
        page.extend(['</div><details><summary>两种选择共同看到的最后两对图</summary><div class="row">',
                     image(shots[0][7], '1.625 秒'), image(shots[0][8], '出口 · 2 秒'),
                     '</div></details></article>'])
    page.append('<footer>候选保护与强制排序分开计数。详见同目录的实验报告和 stream.json。</footer></body></html>')
    html = ''.join(page)+'\n'
    audit = Audit()
    audit.feed(html)
    audit.close()
    assert audit.details == len(cases) and len(frames) == 12*len(cases)
    for x, y in zip(audit.planes, frames, strict=True):
        same(x, y)
    dest = HERE/'witness.html'
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(html.encode())
    assert dest.read_bytes() == html.encode()


def run(lock):
    verify(lock)
    i, _, mode, arm, left, right, _ = CASE
    cases = {}
    count = 0
    for j, law in product(range(SHARDS), LAWS):
        src, *outputs = paths(law, j)
        raw = load(src)
        for b, file in enumerate(outputs):
            out = load(file)
            y = true_link(raw, out, ROWS)
            valid = raw['keep'][i]
            q = out['address']
            bit = ((mode[:, None] == 1) & (raw['flip'][i, None] == q+1)).astype(int)
            error = out['joint'][ROWS[:, None], [0, 1], -1, bit] != y[:, None]
            a6 = out['timings'][:, 5]
            z = out['timings'][:, 3]
            pair, shield = out['added_times'][:, [3, 6]].T
            now = error[ROWS, shield]
            old = error[ROWS, pair]
            safe = (left != 0) & (right != 0)
            for tag, chosen in [('avoided', safe & (a6 == 0) & (shield == 1) & error[:, 0] & ~now),
                                ('rescued', (z == 1) & (shield == 0) & error[:, 1] & ~now),
                                ('damaged', (z == 1) & (shield == 0) & ~error[:, 1] & now),
                                ('missed', (shield == 1) & ~error[:, 0] & now),
                                ('pairwin', ~old & now), ('pairloss', old & ~now)]:
                if tag not in cases and (chosen & valid).any():
                    row = np.flatnonzero(chosen & valid)[0]
                    cases[tag] = example(tag, raw, out, row, j, law, b, y)
            for source in (0, 1):
                rng = np.random.default_rng([451941, j, LAWS.index(law), b, source])
                row = rng.choice(ROWS[valid & (arm == source)])
                for method in ADDED:
                    check(raw, out, row, method)
                    count += 1
    assert count == 896
    dump(HERE/'stream.json', dict(lock=lock, random=count, cases=cases))
    display(cases)
    print('RISK_STREAM', count, list(cases))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    run(ap.parse_args().lock)
