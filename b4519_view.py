"""Generate a self-contained, script-free evidence sheet for two B45.19a pairs."""
import argparse
from base64 import b64encode, b64decode
import csv
from hashlib import sha256
from html.parser import HTMLParser
import json
import struct
import zlib
import numpy as np
from b4518_core import load, same, digest
from b4519_design import HERE


def png(gray):
    """Lossless native-resolution visualization of the simulator's sensor values."""
    assert gray.shape == (120, 160) and gray.dtype == np.uint8
    def number(n):
        return struct.pack('>I', n)
    def chunk(name, body):
        return number(len(body))+name+body+number(zlib.crc32(name+body))
    header = number(160)+number(120)+bytes([8, 0, 0, 0, 0])
    samples = b''.join(b'\0'+row.tobytes() for row in gray)
    return (bytes.fromhex('89504e470d0a1a0a')+chunk(b'IHDR', header)+
            chunk(b'IDAT', zlib.compress(samples, 9))+chunk(b'IEND', b''))


def read_png(uri):
    header, data = uri.split(',', 1)
    assert header == 'data:image/png;base64'
    raw = b64decode(data, validate=True)
    assert raw[:8].hex() == '89504e470d0a1a0a'
    p = 8
    for key in [b'IHDR', b'IDAT', b'IEND']:
        size = int.from_bytes(raw[p:p+4], 'big')
        assert raw[p+4:p+8] == key
        content = raw[p+8:p+8+size]
        assert int.from_bytes(raw[p+8+size:p+12+size], 'big') == zlib.crc32(key+content)
        if key == b'IHDR':
            assert struct.unpack('>IIBBBBB', content) == (160, 120, 8, 0, 0, 0, 0)
        if key == b'IDAT':
            gray = np.frombuffer(zlib.decompress(content), 'u1').reshape(120, 161)
            assert not gray[:, 0].any()
        p += 12+size
    assert p == len(raw)
    return gray[:, 1:]


class Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.details = 0
        self.visible = 0
        self.planes = []

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        assert tag not in ('script', 'iframe', 'link', 'object', 'embed', 'video', 'audio')
        assert not any(k.startswith('on') for k in props)
        if tag == 'details':
            self.details += 1
            self.visible += int('open' in props)
        if tag == 'img':
            assert props['alt']
            self.planes.append(read_png(props['src']))


STYLE = """
*{box-sizing:border-box}
body{margin:0 auto;padding:clamp(14px,4vw,46px);max-width:1000px;background:#f4f6f7;
color:#192d3a;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2{letter-spacing:-.03em;line-height:1.35;margin:.45em 0}
h1{font-size:clamp(23px,4vw,34px)}
h2{font-size:clamp(19px,3vw,24px)}
header{border-top:5px solid #145b5a;margin-bottom:24px;padding-top:14px}
header b,small{font-size:14px;color:#315f66}
article,section{background:white;border:1px solid #dbe3e7;border-radius:12px;
padding:clamp(12px,3vw,26px);margin:18px 0}
summary{cursor:pointer;padding:10px 2px}
summary:focus-visible{outline:2px solid #008474}
details{border-top:1px solid #dbe3e7}
details[open]{padding-bottom:10px}
summary b{min-width:8em;display:inline-block}
summary span{float:right}
summary em{color:#aa420e;font-style:normal;font-weight:650}
p{margin:10px 0 14px}
.triplet{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}
figure{min-width:0;margin:0}
figcaption{font-size:14px;color:#435969;text-align:center}
.sensor{position:relative;overflow:hidden;aspect-ratio:4/3;background:black;border-radius:3px}
img{width:100%;height:auto;display:block;image-rendering:pixelated;position:absolute;left:0;top:0}
input{accent-color:#087367;vertical-align:middle;width:17px;height:17px}
label{cursor:pointer;color:#134e4a;font-size:15px}
input:checked~article .sensor img{width:var(--w);left:var(--x);top:var(--y)}
.ranks{display:grid;grid-template-columns:8em 1fr 5em;align-items:center;gap:8px 14px}
.ranks strong{text-align:right}
.track{background:#edf1f2;height:10px;border-radius:8px}
.track i{display:block;height:100%;background:#638093;border-radius:8px}
.track .green{background:#0d756c}
.out{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
.out span{border:1px solid #c4dfda;border-radius:6px;padding:6px 10px;color:#0a625a}
.out span.miss{color:#a13c0e;border-color:#efc39f;background:#fffbf6}
footer{font-size:14px;color:#4c626d}
@media(max-width:550px){
body{font-size:14px}summary b{min-width:0}summary span{float:none;display:block;margin-left:16px}
.ranks{grid-template-columns:6.3em 1fr 4.9em;gap:8px}figcaption{font-size:12px}}
"""


def window(a, b):
    """Same crop across all frames in one camera, preserving all nonzero pixels."""
    support = np.maximum(a, b).max(axis=0)
    y, x = np.nonzero(support)
    for scale in (4, 3, 2, 1):
        w, h = 160//scale, 120//scale
        cx = (x.min()+x.max()+1)//2
        cy = (y.min()+y.max()+1)//2
        left = min(max(0, cx-w//2), 160-w)
        top = min(max(0, cy-h//2), 120-h)
        if (left+2 <= x.min() and x.max() < left+w-2 and
                top+2 <= y.min() and y.max() < top+h-2):
            return f'--w:{scale*100}%;--x:{-left*scale*100/160:g}%;--y:{-top*scale*100/120:g}%'
    return '--w:100%;--x:0%;--y:0%'


def gallery(u, v, names, opened, expected):
    for field in ['hom', 'times', 'width', 'polarity']:
        same(u[field], v[field])
    a, b = u['gray'], v['gray']
    assert a.shape == b.shape == (9, 2, 120, 160)
    diff = np.abs(a.astype(int)-b).astype('u1')
    boxes = [window(a[:, eye], b[:, eye]) for eye in (0, 1)]
    result = []
    for j, moment in enumerate(u['times']):
        count = int((diff[j] > 0).sum())
        text = '两台逐像素相同' if not count else f'<em>{count:,} 个像素不同</em>'
        active = ' open' if j+1 in opened else ''
        result.append(f'<details{active}><summary><b>第 {j+1} 对　{moment:g} 秒</b><span>{text}</span></summary>')
        result.append('<div class="triplet">')
        for eye in range(2):
            for what, array in zip([*names, '绝对差'], [a, b, diff], strict=True):
                plane = array[j, eye]
                expected.append(plane)
                data = b64encode(png(plane)).decode('ascii')
                note = ('左' if eye == 0 else '右')+'相机 · '+what
                result.append(f'<figure style="{boxes[eye]}"><div class="sensor">'
                              f'<img width="160" height="120" alt="第 {j+1} 对，{note}" '
                              f'src="data:image/png;base64,{data}"></div>'
                              f'<figcaption>{note}</figcaption></figure>')
        result.append('</div></details>')
    return ''.join(result)


def bars():
    def read(file):
        with (HERE/file).open('r', encoding='utf8', newline='') as f:
            return [r for r in csv.DictReader(f) if r['trial'] == 'CY' and r['panel'] == 'All']
    results = {(r['clock'], r['reader']):float(r['error_pct']) for r in read('results.csv')}
    ext = next(r for r in read('template.csv') if r['clock'] == 'I')
    results['I', 'E6'] = int(ext['E6'])*100/int(ext['n'])
    assert results['I', 'J'] == results['Z', 'J']
    ranking = [('I', 'G'), ('I', 'B'), ('Phase', 'J'), ('Q', 'J'), ('I', 'J'),
               ('Z', 'J'), ('I', 'K'), ('I', 'E'), ('I', 'T2'), ('I', 'E6')]
    body = ['<div class="ranks">']
    for c, h in ranking:
        pct = results[c, h]
        assert 0 <= pct <= 30
        style = 'green' if (c, h) == ('I', 'J') else ''
        body.append(f'<span>{c} + {h}</span><div class="track"><i class="{style}" '
                    f'style="width:{pct/30*100:.8f}%"></i></div><strong>{pct:.3f}%</strong>')
    return ''.join(body)+'</div>'


def values(rows):
    text = []
    for tag, truth, chosen, score in rows:
        css = 'miss' if chosen != truth else ''
        text.append(f'<span class="{css}">{tag}　真值 {truth}，J 选 {chosen}，偏好分 {score:.4f}</span>')
    return '<div class="out">'+''.join(text)+'</div>'


def build(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    meta = json.loads((HERE/'decomposition.json').read_bytes())
    assert meta['lock'] == lock and meta['witness']
    one = json.loads((HERE/'shift_example.json').read_bytes())
    two = json.loads((HERE/'witness.json').read_bytes())
    details = [(k, one[k]['truth'], one[k]['J'], one[k]['J_preference']) for k in ('D', 'C')]
    prefix = [(a['motion'], a['truth'], a['forced'], a['preference']) for a in two['example']]
    assert details[0][1] == details[1][1] == details[0][2] != details[1][2]
    assert details[1][3] >= .95 and prefix[0][1] != prefix[1][1]
    d, c = [load(HERE/('shift_'+k+'.npz')) for k in ('D', 'C')]
    f, v = [load(HERE/('example_'+k+'.npz')) for k in ('F', 'C')]
    same(np.flatnonzero((d['gray'] != c['gray']).any((1, 2, 3))), [5])
    same(f['gray'][:6], v['gray'][:6])
    expected = []
    content = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OccLoop · 只改变第六对图</title><style>{STYLE}</style></head>
<body>
<header><b>OccLoop　/　B45.19a　/　双相机仿真</b>
<h1>补拍时刻相同，为什么仍会认错？</h1>
<p>同形工件经过一段不可见的转动后，需要判断出口两件工件与入口的对应关系。0 和 1 表示两种对应方式。J 是冻结的身份读出，I 是决定第七对何时拍的学习规则。</p>
</header>
<input id="zoom" type="checkbox" checked>
<label for="zoom">放大工件区域，取消勾选可查看完整画面</label>
<article><small>01　·　配对反例　·　组 {one['seed']}</small>
<h2>只改变第六对图，J 从正确变成高分错认</h2>
<p>两次运动都在后段分叉，早期转速不同。两台都在 1.25 秒补拍。真值、其他八对图、曝光指令和相机参数完全相同。下例取 Y 条件下按固定顺序找到的第一条此类放行记录。</p>
{values(details)}
<p>展开任一时刻可核对两台图像。绝对差按灰度原值显示，整幅黑色且差异计数为零表示完全一致。</p>
{gallery(d, c, ['D', 'C'], [6], expected)}
</article>
<article><small>02　·　同一前缀　·　组 {two['group']}</small>
<h2>前六对图完全相同，出口身份却相反</h2>
<p>两次开局都让 I 选了 {two['I']}。F 在第一秒分叉，C 在第二秒分叉。后面的画面仍能提供新证据，开局相同只限制当时的选时能力。</p>
{values(prefix)}
{gallery(f, v, ['F', 'C'], [6, 7], expected)}
</article>
<section><small>03　·　C-Y 的全部 180 个放行组</small>
<h2>相同预算下的错认率</h2>
<p>每项有 92,160 次强判，每次九对图和一次快门查询。横条从 0 到 30%。I 与无训练方向规则 Z 的动作完全相同。G、B 分别为强化动态规划和忽略上报的混合策略。K 是另一个冻结读出，E、T2、E6 是几何模板，其中 E6 知道本轮可能的运动公式。</p>
{bars()}
</section>
<footer>偏好分未经概率校准。两个样例用于解释机制，没有用于推断发生频率。汇总统计仅覆盖本轮仿真，完整方案、误排检查和局限见同目录研究报告。</footer>
</body></html>
"""
    audit = Audit()
    audit.feed(content)
    audit.close()
    assert audit.details == 18 and audit.visible == 3 and len(audit.planes) == 108
    for received, actual in zip(audit.planes, expected, strict=True):
        same(received, actual)
    output = content.encode('utf8')
    target = HERE/'comparison.html'
    if not target.exists():
        with target.open('xb') as f:
            f.write(output)
    assert target.read_bytes() == output
    print('RISK_VIEW', len(output), sha256(output).hexdigest())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    build(ap.parse_args().lock)
