"""Reconstruct paid histories and selected paired examples. These are descriptive only."""
import argparse
import numpy as np
from b4518_core import load, save, dump, same
from b4519_witness import packet, true_link
from b4519_view import STYLE, Audit, gallery
from b4519b_live import RoleObserver, Query, replay
from b4519b_design import HERE, CASE, ROWS, LAWS, SHARDS, paths, verify

I, R, M, ARM, L, H, W = CASE


def test_history(raw, out, row):
    k = int(out['choice'][row, -1])
    src = packet(raw, row, k)
    observer = RoleObserver(src['hom'])
    size = observer.state_bytes
    stream = zip(*(src[c] for c in ('gray', 'width', 'polarity', 'times')), strict=True)
    for j, frame in enumerate(stream):
        assert observer.expected_seconds == frame[-1]
        result = observer.push(*frame)
        assert observer.state_bytes == size
        if j == 5:
            assert result['clock'] == ('014', '034')[k]
        elif j != 8:
            assert result is None
    assert isinstance(result, Query)
    assert result.seconds == src['times'][5+out['address'][row, k]]
    assert result.alarm == out['alarm'][row, k]
    assert sum(1 << bit for bit in result.candidates) == out['mask'][row, k]
    assert result.split_second_half == out['stages'][row, k, 0]
    assert abs(result.margin-out['values'][row, k, -1]) < 1.e-7
    for bit in [0, 1]:
        forced = result.resolve(bit)['forced']
        for h, name in enumerate('HKJ'):
            assert forced[name] == out['policies'][row, k, h+2, bit]
        assert forced['Rnet'] == out['extra'][row, k, 7] and forced['V'] == out['extra'][row, k, 2]
    return k, size


def example(name, raw, out, row, k, law, j, truth):
    sample = packet(raw, row, k)
    path = HERE/(name+'.npz')
    if not path.exists():
        save(path, **sample)
    data = load(path)
    assert set(sample) == set(data)
    for key, array in data.items():
        same(array, sample[key])
    action = int(out['choice'][row, -1])
    take = dict(shard=j, row=int(row), seed=int(raw['seed'][I[row]]), rig=int(R[row]),
                mode=int(M[row]), arm='XY'[ARM[row]], world=int(W[row]), law=law,
                left='abde'[L[row]], right='abde'[H[row]], clock=['014', '034'][k],
                chosen_by_I=k == action, truth=int(truth[row]), J=int(out['policies'][row, k, 4, 0]),
                Rnet=int(out['extra'][row, k, 7]), V=int(out['extra'][row, k, 2]),
                M6=int(out['extra'][row, k, 1]), Rnet_margin=float(out['values'][row, k, 5]),
                Rnet_late=bool(out['stages'][row, k, 0]), V_late=bool(out['stages'][row, k, 1]))
    if take['chosen_by_I']:
        live = replay(sample, 0)['answer']['forced']
        assert all(live[tag] == take[tag] for tag in ['Rnet', 'J', 'V'])
    return take


def sheet(cases):
    parts = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>OccLoop · 第六对图的两种作用</title><style>', STYLE,
             '</style></head><body><header><b>OccLoop　/　B45.19b　/　双相机仿真</b>',
             '<h1>同样只改第六对图，答案该不该变？</h1>',
             '<p>固定第七对在 1.25 秒拍摄。每个例子只改变第六对，其他八对逐像素相同。'
             '身份 0 和 1 是入口到出口的两种对应方式。橙色标出错认。展开任一时刻可查看原图。</p></header>',
             '<input type="checkbox" id="zoom" checked> <label for="zoom">放大工件，取消可看完整画面</label>']
    samples = []
    for left, right, names, header, note in [
            ('L', 'R', ('慢起步', '快起步'), '共同转动有变化，身份应保持',
             '两条轨迹都在第二秒分叉。按相同世界与故障位置匹配，只有第一秒的共同速度不同。'),
            ('F0', 'F1', ('世界 0', '世界 1'), '第六对留下了分叉方向，身份应改变',
             '第一秒已经分叉。固定晚拍后，第六对是唯一能区分两个世界的观测。这里比较两种相反真值。')]:
        parts.extend(['<article><small>模拟组 '+str(cases[left]['seed'])+'　·　偏移替代 Y</small>',
                      '<h2>'+header+'</h2><p>'+note+'</p>'])
        for name, label in zip((left, right), names, strict=True):
            record = cases[name]
            parts.append('<div class="out"><b>'+label+'　真值 '+str(record['truth'])+'</b>')
            for k in ('J', 'Rnet', 'V', 'M6'):
                flag = ' class="miss"' if record[k] != record['truth'] else ''
                parts.append(f'<span{flag}>{k}　{record[k]}</span>')
            parts.append('</div>')
        data = [load(HERE/(tag+'.npz')) for tag in (left, right)]
        diff = (data[0]['gray'] != data[1]['gray']).sum((1, 2, 3))
        same(np.flatnonzero(diff), [5])
        parts.extend([gallery(*data, names, {6}, samples), '</article>'])
    parts.extend(['<footer>本页为固定晚拍下筛选的示例。逐帧输入只供核对，不能代替全部放行组上的配对统计。'
                  '主试验由冻结时钟 I 自主选时，可能选择早拍。</footer></body></html>'])
    html = ''.join(parts)
    parser = Audit()
    parser.feed(html)
    parser.close()
    assert parser.details == 18 and parser.visible == 2 and len(parser.planes) == 108
    for expected, observed in zip(samples, parser.planes, strict=True):
        same(expected, observed)
    file = HERE/'pairs.html'
    if not file.exists():
        with file.open('xb') as f:
            f.write(html.encode())
    assert file.read_bytes() == html.encode()


def check(lock):
    verify(lock)
    counts, sizes, examples, negative = np.zeros(2, int), set(), {}, None
    # The examples below have no role in metrics. First matching released Y
    # pair in shard, image style and row order. Save both states of each pair.
    for j in range(SHARDS):
        for tag in ('', 'T'):
            records = []
            for letter in 'FLR':
                law = letter+tag
                raw, out = (load(p) for p in paths(law, j))
                y = true_link(raw, out, ROWS)
                records.append((raw, out, y))
                for g in range(40):
                    row = 256*g+(19*g+37*j+79*LAWS.index(law))%256
                    a, size = test_history(raw, out, row)
                    counts[a] += 1
                    sizes.add(size)
                candidates = raw['keep'][I] & (ARM == 1)
                k = out['choice'][:, -1]
                x = out['extra'][ROWS, k]
                missed = candidates & (x[:, -1] != y) & (x[:, 2] == y)
                if negative is None and missed.any():
                    row = np.flatnonzero(missed)[0]
                    negative = example('miss', raw, out, row, int(k[row]), law, j, y)
            f, slow, fast = records
            good = f[0]['keep'][I] & (ARM == 1)
            if 'F0' not in examples:
                ok = good & (L != 0) & (H != 0) & (f[1]['extra'][:, 1, 7] == f[2])
                sel = np.flatnonzero(ok[::2] & ok[1::2])
                if len(sel):
                    for w in (0, 1):
                        name = 'F'+str(w)
                        examples[name] = example(name, *f[:2], 2*sel[0]+w, 1, 'F'+tag, j, f[2])
            if 'L' not in examples:
                stable = good.copy()
                for raw, out, truth in [slow, fast]:
                    stable &= (out['choice'][:, -1] == 1) & (out['extra'][:, 1, 7] == truth)
                changed = slow[1]['policies'][:, 1, 4, 0] != fast[1]['policies'][:, 1, 4, 0]
                if (changed & stable).any():
                    row = np.flatnonzero(changed & stable)[0]
                    for letter, data in [('L', slow), ('R', fast)]:
                        examples[letter] = example(letter, *data[:2], row, 1, letter+tag, j, data[2])
        print('ROLE_STREAM', j, int(counts.sum()), flush=True)
    assert len(sizes) == 1 and counts.sum() == 720
    if len(examples) == 4:
        sheet(examples)
    if negative is not None:
        examples['miss'] = negative
    dump(HERE/'stream.json', dict(lock=lock, examples=examples, early=int(counts[0]), late=int(counts[1]),
                                  state_bytes=int(sizes.pop()), replies=720*5*2))
    print('ROLE_STREAM_DONE', counts.tolist(), sorted(examples))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    check(ap.parse_args().lock)
