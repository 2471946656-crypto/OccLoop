"""Find both directions of the seventh-pair intervention and render their paid pixels.

Examples are first qualifying pairs from the frozen release in file order. They
do not define any model settings. Never use a paired input for online inference.
"""
import argparse
from base64 import b64encode
import csv
import json
import numpy as np
from b4518_core import load, same, dump, save
from b4519_witness import true_link
from b4519_view import png, STYLE, Audit, window
from b4519d_design import verify, HERE, paths, LAWS, SHARDS, CASE, ROWS
from b4519d_examples import check


def select(phase):
    """Two opposite labels indistinguishable on one schedule, both correct on the other."""
    for j in range(SHARDS):
        for law in LAWS:
            if int(law[0] == 'D') != phase:
                continue
            src, file, _ = paths(law, j)
            raw, out = load(src), load(file)
            target = true_link(raw, out, ROWS)
            i, r, m, a, l, h, w = CASE
            gate = raw['keep'][i] & (a == 0) & (l == 3*phase) & (h == 3*phase)
            timing = (out['timings'][:, 5] == 0) & (out['timings'][:, 2] == 1)
            ok = (out['joint'][:, phase, -1] == target[:, None]).all(1)
            use = gate & timing & ok & ok[ROWS ^ 33]
            if not use.any():
                continue
            row = int(np.flatnonzero(use)[0])
            payloads, record = {}, {}
            for tag, idx in [('O', row), ('P', row ^ 33)]:
                for method in ['A6', 'I']:
                    ref = law[0]+method+tag
                    inp, item = check(raw, out, idx, method)
                    f = HERE/(ref+'.npz')
                    if not f.exists():
                        save(f, **inp)
                    actual = load(f)
                    assert set(actual) == set(inp)
                    for key in actual:
                        same(actual[key], inp[key])
                    k = int(method == 'I')
                    assert item['clock'] == ('034' if k else '014')
                    address = int(out['address'][idx, k])
                    status = int(m[idx] and raw['flip'][i[idx]] == address+1)
                    payloads[method, tag] = inp
                    record[ref] = dict(label=int(target[idx]), source=tag*2, row=idx, shard=j,
                                       seed=int(raw['seed'][i[idx]]), law=law, status=status, **item)
            for method in ('A6', 'I'):
                x, y = payloads[method, 'O'], payloads[method, 'P']
                u, v = (record[law[0]+method+s] for s in ['O', 'P'])
                assert u['label'] != v['label']
                for field in ['times', 'width', 'polarity', 'hom']:
                    same(x[field], y[field])
                diff = np.abs(x['gray'].astype(int)-y['gray']).sum((1, 2, 3))
                if int(method == 'I') == phase:
                    same(np.flatnonzero(diff), [6])
                else:
                    same(diff, 0)
                    assert u['status'] == v['status'] and u['replies'] == v['replies']
            for tag in ('O', 'P'):
                x, y = payloads['A6', tag], payloads['I', tag]
                same(x['hom'], y['hom'])
                for field in ['times', 'gray', 'width', 'polarity']:
                    same(np.delete(x[field], 6, axis=0), np.delete(y[field], 6, axis=0))
            return record
    raise ValueError('No qualifying example')


def picture(img, box, caption, frames):
    frames.append(img)
    code = b64encode(png(img)).decode('ascii')
    return (f'<figure style="{box}"><div class="sensor"><img width="160" height="120" '
            f'alt="{caption}" src="data:image/png;base64,{code}"></div>'
            f'<figcaption>{caption}</figcaption></figure>')


def panel(phase, method, data, frames):
    labels = [phase+method+x for x in ('O', 'P')]
    x, y = (load(HERE/(s+'.npz')) for s in labels)
    at = x['times'][6]
    boxes = [window(x['gray'][:, eye], y['gray'][:, eye]) for eye in [0, 1]]
    count = int((x['gray'][6] != y['gray'][6]).sum())
    text = f'第七对相差 {count} 个像素' if count else '九对图逐像素相同'
    panels = [f'<section><b>{method}　{at:g} 秒</b><p>{text}</p>']
    for eye, key in enumerate(['左', '右']):
        panels.append('<div class="row">')
        for src, img in zip(['甲', '乙'], [x, y], strict=True):
            panels.append(picture(img['gray'][6, eye], boxes[eye], f'{src} · {key}相机', frames))
        panels.append('</div>')
    panels.append('<div class="out">')
    for s, name in zip(labels, ['甲', '乙'], strict=True):
        row = data[s]
        truth = row['label']
        answer = row['replies'][row['status']]['forced']['Joint']
        ok = answer == truth
        css, word = ('', '对') if ok else ('miss', '错')
        panels.append(f'<span class="{css}">{name}　答 {answer} · 真 {truth} · {word}</span>')
    panels.append('</div></section>')
    return ''.join(panels)


def shared(phase, frames):
    x = load(HERE/(phase+'IO.npz'))
    boxes = [window(x['gray'][:, eye], x['gray'][:, eye]) for eye in [0, 1]]
    content = ['<details><summary>展开其余八对图。甲、乙和两种选时共用。</summary><div class="strip">']
    for t, sec in enumerate(x['times']):
        if t == 6:
            continue
        content.append(f'<div><small>第 {t+1} 对　{sec:g} 秒</small>')
        for eye, key in enumerate(['左', '右']):
            content.append(picture(x['gray'][t, eye], boxes[eye], key+'相机', frames))
        content.append('</div>')
    return ''.join(content)+'</div></details>'


def readout(tag, title, example, frames):
    inp = load(HERE/(tag+'.npz'))
    truth = example['label']
    reply = example['replies'][example['status']]['forced']
    first = 5 if example['law'].startswith('F') else 7
    items = [f'<section><b>{title}　·　真值 {truth}</b>',
             f'<p>V 答 {reply["V"]}，Joint 答 {reply["Joint"]}。'
             f'第 {first+1} 对两台均出现错检。</p>']
    for eye, name in enumerate(['左', '右']):
        seq = inp['gray'][:, eye]
        box = window(seq, seq)
        items.append('<div class="row">')
        for j in (first, 6):
            name_at = f'{name} · 第 {j+1} 对 · {inp["times"][j]:g} 秒'
            items.append(picture(seq[j], box, name_at, frames))
        items.append('</div>')
    return ''.join(items)+'</section>'


def generate(lock):
    verify(lock)
    data = {**select(0), **select(1)}
    dump(HERE/'witness.json', dict(lock=lock, examples=data))
    with (HERE/'results.csv').open(encoding='utf8', newline='') as f:
        rows = {s['reader']:s for s in csv.DictReader(f) if s['clock'] == 'A6' and s['subset'] == 'All'}
    cases = json.loads((HERE/'stream.json').read_bytes())['cases']
    frames = []
    style = ('.panels,.row,.strip{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}'
             '.strip{grid-template-columns:repeat(4,minmax(0,1fr))}.row{gap:5px;margin:7px 0}'
             '.panels section{margin:8px 0;padding:14px;background:#f7fafa}'
             'summary{color:#0c645e}.out span{padding:5px 8px;font-size:14px}'
             'h3{margin-top:0}@media(max-width:700px){.panels{grid-template-columns:1fr}'
             '.strip{grid-template-columns:repeat(2,minmax(0,1fr))}}')
    parts = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>OccLoop · 一次补拍，两个相反的结果</title><style>', STYLE, style,
             '</style></head><body><header><b>OccLoop　/　B45.19d　/　双相机仿真</b>',
             '<h1>一次补拍，两个相反的结果</h1>',
             '<p>两条轨迹产生相同的入口、出口画面，但两个工件在出口的身份对应相反。'
             '甲与乙分别表示这两个世界。每次只能按一种选时拍九对图，再查询一次快门状态。'
             '下列示例用正确回复显示首选身份。0 与 1 表示两种出口对应。</p></header>',
             '<input type="checkbox" id="zoom" checked> <label for="zoom">放大工件，取消可看原始视野</label>']
    for phase, title, desc in [
        ('F', '第一秒分叉，早拍保住身份', '第六对两台均错检。早拍能再看到一次分叉，晚拍时分叉已经结束。'),
        ('D', '第二秒分叉，早拍丢掉身份', '第八对两台均错检。早拍只看见共同运动，晚拍才能补上分叉证据。')]:
        seed = data[phase+'IO']['seed']
        parts.extend([f'<article><small>{phase}　/　组 {seed}</small><h2>{title}</h2><p>{desc}</p>',
                      '<div class="panels">', panel(phase, 'A6', data, frames),
                      panel(phase, 'I', data, frames), '</div>', shared(phase, frames), '</article>'])
    parts.extend(['<article><h2>两台都前后矛盾时，改判也会带来误伤</h2>',
                  '<p>下列两个例子分别展示一次纠正和一次新增错认。每个例子内的 V 和 Joint 使用完全相同的九对图。'
                  '靠近出入口的双目图放在左列，第七对放在右列。</p><div class="panels">',
                  readout('rescued', '纠正', cases['rescued'], frames),
                  readout('damaged', '误伤', cases['damaged'], frames), '</div>'])
    row = rows['Joint']
    fixed, lost = [int(row[k])/20 for k in ['saved20', 'lost20']]
    parts.extend([f'<p>同一 A6 下，全部 {int(row["n"]):,} 行计入 5% 回复误码后，'
                  f'相对 V 期望纠正 {fixed:,.2f} 次，新增 {lost:,.2f} 次，净减少 {fixed-lost:,.2f} 次错认。</p>',
                  '</article><footer>案例按公开文件顺序选取，展示机制，不代表出现频率。时刻示例一方的两套输入完全相同，'
                  '另一方仅第七对图不同。图片以传感器原始灰度无损嵌入。所有方法保留两个身份候选。</footer>',
                  '</body></html>'])
    doc = ''.join(parts)+'\n'
    reader = Audit()
    reader.feed(doc)
    reader.close()
    assert reader.details == 2 and len(reader.planes) == len(frames) == 56
    for i, x in enumerate(frames):
        same(x, reader.planes[i])
    path = HERE/'witness.html'
    if not path.exists():
        with path.open('xb') as f:
            f.write(doc.encode())
    assert path.read_bytes() == doc.encode()
    print('JOINT_WITNESS', len(data), len(frames), len(doc.encode()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    generate(ap.parse_args().lock)
