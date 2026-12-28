"""Build two offline views of the B45.13 construction from the archived arrays."""
from base64 import b64encode
import json
import cv2
import numpy as np
from b4513_grid import ROOT, digest

FONT = "system-ui,'Microsoft YaHei','Noto Sans CJK SC',sans-serif"
DARK,BLUE,ORANGE,RED = '#152d42','#005e90','#ad4606','#9e2342'
TAG = ('历史','历史','历史','历史','入口','补拍一','补拍二','补拍三','出口')
TEXT = (
    '两条轨迹的历史记录相同，两个工件在入口前保持静止。',
    '两条轨迹的历史记录相同，两个工件在入口前保持静止。',
    '两条轨迹的历史记录相同，两个工件在入口前保持静止。',
    '两条轨迹的历史记录相同，两个工件在入口前保持静止。',
    '从相同入口开始，甲、乙只是复核用的身份标记。相机看到两个无标记圆盘。',
    '两组工件回到同样的位置，运动方向相反。对称曝光抹去了前后顺序。',
    '轨迹 A 在这一刻的图像被旋转 −0.6156 弧度，与轨迹 B 的正常曝光重合。',
    '这次轨迹 B 的图像被旋转 +1.3656 弧度，与轨迹 A 的正常曝光重合。',
    '两条轨迹的甲、乙互换了出口位置。两个相机仍然给出逐像素相同的画面。')


def label(x,y,s,size=15,fill=DARK,bold=500,align='middle'):
    return (f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{fill}" '
            f'font-size="{size}" font-weight="{bold}">{s}</text>')


def scene(d,w,i,x,y,scale):
    """Only the colored annotations carry an identity. Axes in the working plane."""
    def position(z):
        return x+scale*z[0], y-scale*z[1]
    r = scale*.07
    names = []
    lines = [f'<circle cx="{x}" cy="{y}" r="{scale*.09:.2f}" stroke="#94a8b7" '
             'stroke-dasharray="2 4" fill="none"/>']
    for j,(z,color) in enumerate(zip(d['actual'][w,i],(BLUE,ORANGE))):
        a,b = position(z)
        lines.append(f'<circle cx="{a:.3f}" cy="{b:.3f}" r="{r:.2f}" fill="{color}"/>')
        names += [f'<circle cx="{a:.3f}" cy="{b:.3f}" r="{r*.45:.2f}" fill="{color}"/>',
                  label(round(a,2),round(b+r*.19,2),'甲乙'[j],round(r*.55),'white',700)]
    if d['rotation'][w,i]!=0.:
        for z in d['samples'][w,i,1]:
            a,b = position(z)
            for stroke,width in (('white',4),(RED,2)):
                lines.append(f'<circle cx="{a:.3f}" cy="{b:.3f}" r="{r:.2f}" stroke="{stroke}" '
                             f'stroke-width="{width}" fill="none" stroke-dasharray="5 4"/>')
    return ''.join(lines+names)


def overview(d,times):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1110 558" font-family="{FONT}" '
           'role="img" aria-labelledby="h e">',
           '<title id="h">两条正常运动轨迹，出口身份相反</title>',
           '<desc id="e">两件圆盘在入口位置相同。轨迹 A 的第二次补拍被替换，'
           '轨迹 B 的第三次补拍被替换。红色虚线标出替换位置。</desc>',
           '<rect width="1110" height="558" rx="16" fill="#f3f7fa"/>',
           label(28,42,'相同画面下的两种真实运动',25,DARK,720,'start'),
           label(1082,40,'OccLoop  /  B45.13',16,BLUE,650,'end'),
           label(28,73,'蓝色甲、橙色乙表示真实工件。红色虚线标出替换后的位置。相机里没有身份颜色。',16,DARK,450,'start')]
    for k in range(5):
        i = k+4
        x = 216+192*k
        svg.append(label(x,111,f'{TAG[i]}   {times[i]:g} s',16,DARK,650))
        for w in (0,1):
            y = 203+190*w
            fault = bool(d['rotation'][w,i])
            shade = '#fff0ef' if fault else 'white'
            svg.append(f'<rect x="{x-89}" y="{y-79}" width="178" height="177" rx="9" fill="{shade}"/>')
            svg.append(scene(d,w,i,x,y,433))
            desc = '角度替换' if fault else ('出口位置相反' if i==8 else '正常曝光')
            svg.append(label(x,y+88,desc,14,RED if fault else DARK,550))
            if k==0:
                svg.append(label(60,y+6,'轨迹 '+'AB'[w],19,DARK,720))
    svg += [label(28,534,'入口前四帧完全相同，图中省略。全程 9 个时刻、2 个视角、345,600 个灰度值，差异为 0。',16,DARK,550,'start'),'</svg>']
    return '\n'.join(svg)


def camera(frame,i,j):
    ok,buf = cv2.imencode('.png',frame)
    if not ok:
        raise ValueError('Failed to encode original frame')
    np.testing.assert_array_equal(cv2.imdecode(buf,cv2.IMREAD_UNCHANGED),frame)
    b64 = b64encode(buf).decode('ascii')
    return (f'<figure><figcaption>相机 {j+1} · A/B 共用</figcaption>'
            f'<img width="160" height="120" alt="时刻 {i+1} 的相机 {j+1} 原图" '
            f'src="data:image/png;base64,{b64}"></figure>')


def panel(d,times,i):
    parts = [f'<section id="panel{i}"><h2>{TAG[i]}　{times[i]:g} 秒</h2>',
             f'<p>{TEXT[i]}</p><div class="grid">']
    for w in (0,1):
        note = '角度替换' if d['rotation'][w,i] else '正常曝光'
        parts.append(f'<figure><figcaption>轨迹 {"AB"[w]} · {note}</figcaption>'
                     f'<svg viewBox="0 0 264 198" role="img" aria-label="工件真实位置与替换位置">'
                     f'{scene(d,w,i,132,99,567)}</svg></figure>')
    for j in (0,1):
        parts.append(camera(d['frames'][0,i,j],i,j))
    parts.append('</div></section>')
    return '\n'.join(parts)


def page(d,times):
    style = """
*{box-sizing:border-box}body{color:#152d42;background:#eff4f7;margin:0;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1196px;margin:auto;padding:clamp(12px,3vw,44px)}p{margin:.5rem 0 1rem}b{color:#005e90}
h1{font-size:clamp(23px,4vw,38px);letter-spacing:.02em;margin:.5rem 0}h2{margin:0;font-size:21px}
nav{display:grid;gap:5px;grid-template-columns:repeat(9,1fr);margin:24px 0 12px}
input{position:absolute;width:1px;height:1px;opacity:0}
label{cursor:pointer;font-size:14px;border-radius:9px;color:#24415a;background:#dfe9ef;text-align:center;padding:7px 1px}
label:hover{background:#c4dce7}small{display:block;font-size:12px}section{display:none;background:white;padding:18px;border-radius:12px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
figure{margin:0;text-align:center;font-size:14px;background:#f1f5f8;padding-top:8px;border-radius:8px;overflow:hidden}
figcaption{margin:0 0 8px;font-weight:600}img,svg{width:100%;height:auto;display:block}img{image-rendering:pixelated}
footer{font-size:14px;color:#3e5568;padding:8px 4px}em{color:#9e2342;font-style:normal}
@media(max-width:780px){nav{grid-template-columns:repeat(3,1fr)}.grid{grid-template-columns:1fr 1fr}
small{display:inline;margin-left:6px}figure{font-size:12px}section{padding:12px}}
"""
    rules,choices,buttons,panels = [],[],[],[]
    for i,t in enumerate(times):
        rules.append(f'#t{i}:checked~#panel{i}{{display:block}}'
                     f'#t{i}:checked~nav [for=t{i}]{{color:white;background:#005e90}}'
                     f'#t{i}:focus-visible~nav [for=t{i}]{{outline:3px solid #ad4606}}')
        checked = ' checked' if i==8 else ''
        choices.append(f'<input type="radio" name="time" id="t{i}" aria-controls="panel{i}"{checked}>')
        buttons.append(f'<label for="t{i}">{TAG[i]}<small>{t:g} s</small></label>')
        panels.append(panel(d,times,i))
    return '\n'.join(['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>两条轨迹，同一组画面 · OccLoop B45.13</title>',
        '<style>',style,*rules,'</style><main><b>OccLoop　/　B45.13　/　双相机反例</b>',
        '<h1>两条轨迹，同一组画面</h1>',
        '<p>选择一个时刻，比较两条运动轨迹和传给算法的相机原图。蓝色甲、橙色乙表示工件的真实身份。'
        '<em>红色虚线</em>表示该时刻替换后的位置。相机里没有身份标记。</p>',
        *choices,'<nav aria-label="观测时刻">',*buttons,'</nav>',*panels,
        '<footer><p><b>9 个时刻 × 2 台相机 · 345,600 个灰度值全相同</b></p>',
        '<p>所有位置图使用相同的尺度，虚线圈画在曝光中心时刻，未加相机扰动。两路原图按像素存储。'
        '两条轨迹均满足正常运动界，各有一次内部观测被替换。假设两者等可能，任何强制选择的平均错误率都是 50%。'
        '这个结论仅限这对构造场景，不能用来估计现场频率。</p></footer></main></html>'])


def main():
    summary = json.loads((ROOT/'twins.json').read_text(encoding='utf-8'))
    if digest(ROOT/'twins.npz')!=summary['sha256']:
        raise ValueError('Unexpected example data')
    with np.load(ROOT/'twins.npz') as f:
        d = dict(f)
    np.testing.assert_array_equal(d['frames'][0],d['frames'][1])
    for name,render in [('svg',overview),('html',page)]:
        out = ROOT/('twins.'+name)
        out.write_text(render(d,summary['times'])+'\n',encoding='utf-8',newline='\n')
        print(out,out.stat().st_size)


if __name__=='__main__':
    main()
