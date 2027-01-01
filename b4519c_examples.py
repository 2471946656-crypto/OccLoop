"""Replay actual nine-pair inputs and extract a transparent timing witness, never a test set."""
import argparse
from itertools import product
import numpy as np
from b4518_core import TIMES, save, load, dump, same
from b4518d_eyes import MENU
from b4519_witness import true_link
from b4519_view import STYLE, Audit, gallery
from b4519c_design import verify, HERE, CASE, ROWS, LAWS, SHARDS, ARMS, paths, CLOCKS
from b4519c_live import replay, STRATA


def packet(raw, out, row, k):
    i, r = CASE[:2, row]
    slots = MENU[k]
    images = np.zeros((9, 2, 19200), 'u1')
    images[:4] = raw['white'][i].reshape(4, 2, -1)
    images[4] = raw['entry'][i, r].reshape(2, -1)
    cuts = np.r_[0, raw['counts'].ravel().cumsum(dtype='i8')]
    sources = out['key'][out['lookup'][k, row]]
    for j, pair in enumerate(sources):
        for eye, source in enumerate(pair):
            q = 2*source+eye
            section = slice(cuts[q], cuts[q+1])
            images[5+j, eye, raw['index'][section]] = raw['pixels'][section]
    return dict(gray=images.reshape(9, 2, 120, 160), hom=raw['hom'][i], times=TIMES[slots],
                width=raw['width'][i, slots], polarity=raw['polarity'][i, slots])


def check(raw, out, row, method):
    k = int(out['timings'][row, CLOCKS.index(method)])
    inp = packet(raw, out, row, k)
    short = {key:(v if key == 'hom' else v[:6]) for key, v in inp.items()}
    before = replay(short, 0, method)
    assert before['clock'] == CLOCKS[k] and 'answer' not in before
    for bit in (0, 1):
        got = replay(inp, bit, method)
        assert got['clock'] == before['clock'] and got['layer'] == STRATA[out['layer'][row, k]]
        np.testing.assert_allclose(got['phase_hazard_common'], out['likelihood'][row], atol=1.e-7)
        info = got['answer']
        assert info['query_seconds'] == inp['times'][5+out['address'][row, k]]
        assert sum(1 << x for x in info['retained']) == out['mask'][row, k]
        assert info['alarm'] == out['alarm'][row, k]
        expected = np.r_[out['policies'][row, k, 2:5, bit], out['extra'][row, k, [2, 7]],
                         out['added'][row, k]]
        same([info['forced'][h] for h in ['H', 'K', 'J', 'V', 'Rnet', 'D', 'Mix']], expected)
    return inp, got


def retain(label, raw, out, row, method, block, j, law, truth):
    inp, result = check(raw, out, row, method)
    p = HERE/(label+'.npz')
    if not p.exists():
        save(p, **inp)
    stored = load(p)
    assert set(stored) == set(inp)
    for key in inp:
        same(inp[key], stored[key])
    i, r, mode, a, left, right, world = CASE[:, row]
    item = dict(shard=j, row=int(row), block=block, law=law, condition=ARMS[block][a],
                left='abde'[left], right='abde'[right], seed=int(raw['seed'][i]), mode=int(mode),
                rig=int(r), true_world=int(world), label=int(truth[row]), **result)
    return item


def page(cases):
    parts = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>OccLoop · 身份歧义与第七次曝光</title><style>', STYLE,
             '</style></head><body><header><b>OccLoop　/　B45.19c　/　双相机仿真</b>',
             '<h1>同样九对图，第七对何时拍？</h1>',
             '<p>同一组的两个世界在出口有相反身份。第六对两台相机均发生错检，一边用相反世界的偏转图，'
             '另一边用原世界的偏转图。两种策略都只能看前六对来选时。展开各行可逐像素核对。</p></header>',
             '<input type="checkbox" id="zoom" checked> <label for="zoom">放大工件，取消可看完整画面</label>']
    planes = []
    for method, title in [('I', '晚拍，两个世界的图像完全相同'), ('A6', '早拍，只有第七对出现差异')]:
        a, b = [method+t for t in ('O', 'P')]
        x, y = cases[a], cases[b]
        assert x['label'] != y['label'] and x['seed'] == y['seed']
        packets = [load(HERE/(name+'.npz')) for name in (a, b)]
        differences = (packets[0]['gray'] != packets[1]['gray']).sum((1, 2, 3))
        same(np.flatnonzero(differences), [] if method == 'I' else [6])
        parts.extend(['<article><small>模拟组 '+str(x['seed'])+'　·　时钟 '+method+'</small>',
                      '<h2>'+title+'</h2>'])
        for record in (x, y):
            parts.append('<div class="out"><b>'+record['condition']+'　真实身份 '+str(record['label'])+'</b>')
            for h in ('V', 'Rnet', 'D', 'Mix'):
                guess = record['answer']['forced'][h]
                flag = ' class="miss"' if guess != record['label'] else ''
                parts.append(f'<span{flag}>{h}　{guess}</span>')
            parts.append('</div>')
        parts.extend([gallery(*packets, ('OO', 'PP'), {7}, planes), '</article>'])
    parts.extend(['<footer>橙色为错认。这里只展示一个有利的例子。完整结果另计所有纠正与新增的错误。'
                  '每种排程只读自己收到的九对图，未把另一时刻的画面输入模型。</footer></body></html>'])
    html = ''.join(parts)
    checker = Audit()
    checker.feed(html)
    checker.close()
    assert checker.details == 18 and checker.visible == 2 and len(checker.planes) == 108
    for expected, saved in zip(planes, checker.planes, strict=True):
        same(saved, expected)
    path = HERE/'witness.html'
    payload = (html+'\n').encode()
    if not path.exists():
        with path.open('xb') as f:
            f.write(payload)
    assert path.read_bytes() == payload


def examples(lock):
    verify(lock)
    cases = {}
    checked = 0
    for j, law in product(range(SHARDS), LAWS):
        src, *answers = paths(law, j)
        raw = load(src)
        for b, file in enumerate(answers):
            out = load(file)
            truth = true_link(raw, out, ROWS)
            allow = raw['keep'][CASE[0]]
            for a in (0, 1):
                chosen = np.flatnonzero(allow & (CASE[3] == a))
                row = chosen[np.random.default_rng([451922, j, LAWS.index(law), b, a]).integers(len(chosen))]
                for method in ('I', 'D6', 'A6'):
                    check(raw, out, row, method)
                    checked += 1
            old = out['timings'][:, 2]
            new = out['timings'][:, 5]
            miss = out['extra'][ROWS, old, 2] != truth
            better = out['extra'][ROWS, new, 2] == truth
            if law[0] == 'F' and b == 0 and 'IO' not in cases:
                witness = (allow & (old == 1) & (new == 0) & (CASE[3] == 0) &
                           (CASE[4] == 0) & (CASE[5] == 0) & better & better[ROWS ^ 33])
                if witness.any():
                    first = int(np.flatnonzero(witness)[0])
                    for method in ('I', 'A6'):
                        for end, row in [('O', first), ('P', first ^ 33)]:
                            label = method+end
                            cases[label] = retain(label, raw, out, row, method, b, j, law, truth)
            if 'harmA' not in cases:
                lost = allow & ~miss & ~better
                if lost.any():
                    row = int(np.flatnonzero(lost)[0])
                    for label, method in [('harmA', 'A6'), ('harmI', 'I')]:
                        cases[label] = retain(label, raw, out, row, method, b, j, law, truth)
    if 'IO' in cases:
        page(cases)
    for a, b in [('IO', 'A6O'), ('IP', 'A6P'), ('harmI', 'harmA')]:
        if a in cases:
            x, y = [load(HERE/(tag+'.npz')) for tag in (a, b)]
            same(x['hom'], y['hom'])
            for key in ('times', 'gray', 'width', 'polarity'):
                same(np.delete(x[key], 6, axis=0), np.delete(y[key], 6, axis=0))
            assert x['times'][6] != y['times'][6]
    assert checked == 216
    dump(HERE/'stream.json', dict(lock=lock, chronological=checked, cases=cases))
    print('TRUST_STREAM', checked, list(cases))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    examples(ap.parse_args().lock)
