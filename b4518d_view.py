"""Bundle one actual ambiguity and all released operating points, offline."""
import argparse
from base64 import b64encode, b64decode
import csv
import json
import numpy as np
from b4518_core import ROOT, load, digest, same

HERE = ROOT/'dual'


def plane(image):
    # Lossless serialization. No resampling, thresholding or replacement.
    x = image.ravel()
    index = np.flatnonzero(x).astype('<u2')
    token = b64encode(index.tobytes()+x[index].tobytes()).decode('ascii')
    buf = b64decode(token, validate=True)
    n = len(buf)//3
    y = np.zeros(19200, 'u1')
    y[np.frombuffer(buf[:2*n], '<u2')] = np.frombuffer(buf[2*n:], 'u1')
    same(x, y)
    return token


def build(lock):
    assert __debug__ and digest(HERE/'bound.json') == lock
    stream = json.loads((HERE/'stream.json').read_bytes())
    facts = json.loads((HERE/'tables.json').read_bytes())
    assert stream['lock'] == facts['lock'] == lock
    assert facts['hashes']['results.csv'] == digest(HERE/'results.csv')
    sample = stream['example']
    truth, images, answers = [], [], []
    row = int(np.flatnonzero(load(HERE/'design.npz')['seed'] == sample['seed'])[0])
    block, i = divmod(row, 40)
    raw, out = [load(HERE/f'D_{block:02d}_{kind}.npz') for kind in ('raw', 'out')]
    for idx, name in enumerate(('sync', 'split0', 'split1')):
        meta = sample['examples'][name]
        file = HERE/meta['file']
        assert digest(file) == meta['sha256']
        packet = load(file)
        j = meta['row']
        if idx == 0:
            times = packet['times']
        same(packet['times'], times)
        slot = int(out['choice'][j, 2])
        assert slot == 0 and j % 2 == int(idx == 2)
        c = np.stack([out['prefix'][i, 0, 4], out['tail'][out['lookup'][slot, j, -1]]])
        z = raw['actual'][i, j % 2, [4, 10]]
        same(out['policies'][j, slot, 2:5, 0], meta['forced'])
        dot = ((c[:, 1]-c[:, 0])*(z[:, 1]-z[:, 0])).sum(1)
        assert (dot != 0).all()
        truth.append(int((dot[0] < 0) != (dot[1] < 0)))
        answers.append(list(map(int, meta['forced'])))
        images.append(packet['gray'])
    assert truth[0] == truth[1] != truth[2]
    same(images[0][:, 0], images[1][:, 0])
    same(images[1][:, 0], images[2][:, 0])
    delta = np.sum(images[1] != images[2], axis=(2, 3))
    assert (delta.sum(1) > 0).sum() == 1 and delta[7, 1] > 0
    rows = []
    with (HERE/'results.csv').open(encoding='utf8', newline='') as f:
        for rec in csv.DictReader(f):
            ids = [rec[key] for key in ('arm', 'panel', 'clock', 'reader')]
            values = [int(rec[key]) for key in ('expected20', 'n', 'twins', 'fused_excluded',
                                                 'protected_excluded')]
            assert abs(5*values[0]/values[1]-float(rec['error_pct'])) < 1.e-11
            rows.append(ids+values)
    assert len(rows) == 192
    return dict(seed=sample['seed'], times=times.tolist(), truth=truth, forced=answers,
                frames=[[[plane(im) for im in pair] for pair in seq] for seq in images],
                delta=delta.tolist(), rows=rows, source=lock)


DOCUMENT = """<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>错检错开后，身份线索还在吗？ · OccLoop B45.18b</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f3f5;color:#17283b;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{width:min(100% - 30px,960px);margin:28px auto 50px}
article{background:white;border:1px solid #d7dde3;border-radius:14px;padding:clamp(14px,3vw,26px);margin:18px 0}
h1,h2,p{margin:0 0 12px}h1{font-size:clamp(23px,4vw,32px);letter-spacing:-.02em}h2{font-size:21px}
small,.note{display:block;font-size:14px;color:#4c6074}.tag{font-size:14px;color:#17615f;font-weight:650;letter-spacing:.04em}
.row{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:12px 0}
select,button{font:inherit;color:inherit;background:white;padding:5px 10px;border-radius:7px;border:1px solid #aab5c2}
button,select,input{cursor:pointer}button.active,button[aria-pressed=true]{background:#174a62;border-color:#174a62;color:white}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #e38130;outline-offset:2px}
#tabs{display:grid;grid-template-columns:repeat(9,1fr);gap:5px;margin:15px 0}
#tabs button{font-variant-numeric:tabular-nums;font-size:14px;padding:6px 0;min-width:0}
.sensors{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
figure{margin:0;min-width:0}canvas{display:block;width:100%;height:auto;background:#111;image-rendering:pixelated;border-radius:6px;margin:6px 0}
.caption{font-size:13px;line-height:1.6}figcaption{font-weight:600}
#counts{margin:12px 0;color:#134e5e;font-weight:620}output{font-variant-numeric:tabular-nums;color:#0b6158;font-weight:650}
#fraction{width:min(210px,58vw);accent-color:#116760}#chart{margin:16px 0;display:grid;gap:9px}
.item{display:grid;grid-template-columns:165px 1fr 80px;gap:12px;align-items:center;font-size:15px}
.track{background:#eef2f5;height:15px;border-radius:3px;overflow:hidden}
.fill{height:100%;background:#4c7595}.test{background:#087969}.physical{background:#967040}
.num{text-align:right;font-variant-numeric:tabular-nums}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:14px 0}
.metrics div{padding:10px;background:#eff5f6;border-radius:8px}.metrics b{font-variant-numeric:tabular-nums;font-size:21px;display:block}
footer{font-size:13px;color:#4b5e70;overflow-wrap:anywhere}
@media(max-width:630px){#tabs{grid-template-columns:repeat(5,1fr)}.sensors{gap:5px}figcaption,.caption{font-size:12px}
.item{grid-template-columns:102px 1fr 68px;gap:7px;font-size:13px}.metrics{gap:4px}.metrics div{padding:7px}.metrics b{font-size:16px}.metrics small{font-size:12px}.row{gap:7px}}
</style>
</head><body>
<main><span class="tag">OccLoop · B45.18b　/　双相机仿真</span>
<h1>错检错开后，身份线索还在吗？</h1>
<p>两台相机在同一时刻拍摄，每台各有一次错检机会。左侧错检留在 1.625 秒，右侧从 1.625 秒移到 0.75 秒。两件工件的出口身份互换，外观保持相同。</p>
<article>
<h2>一组相反身份的仿真序列</h2>
<p id="scenario" class="note"></p>
<div id="tabs" role="group" aria-label="选择九对图中的一对"></div>
<div class="row"><label>查看 <select id="eye"><option value="1">右相机</option><option value="0">左相机</option></select></label><strong id="stamp"></strong></div>
<div class="sensors">
<figure><figcaption>同时错检 · 两世界</figcaption><canvas id="im0" width="160" height="120" role="img" aria-label="同时错检的单台画面"></canvas><div class="caption" id="c0"></div></figure>
<figure><figcaption>错开 · 世界甲</figcaption><canvas id="im1" width="160" height="120" role="img" aria-label="错开时世界甲的画面"></canvas><div class="caption" id="c1"></div></figure>
<figure><figcaption>错开 · 世界乙</figcaption><canvas id="im2" width="160" height="120" role="img" aria-label="错开时世界乙的画面"></canvas><div class="caption" id="c2"></div></figure>
</div>
<div id="counts" aria-live="polite"></div>
<p class="note">图像来自模拟相机的原始 8 位灰度值。下方列的是看完九对图后的强制排序。0 表示出口检测顺序与入口一致，1 表示调换。真值只在离线评分时使用。</p>
</article>
<article>
<h2>360 个放行组的强制错认率</h2>
<p class="note">所有方法共用九对图和一次上报。下方按两组已测分布加权，调整比例不会重新训练，也不改变上面的示例。</p>
<div class="row">
<label>干扰 <select id="arm"><option value="M">拟态替代 M</option><option value="R">随机替代 R</option></select></label>
<label>第七对选时 <select id="clock"><option>U</option><option>Phase</option><option>014</option><option>034</option><option>C</option><option>V</option></select></label>
</div>
<div class="row"><label for="fraction">两台错检同时发生的比例</label>
<input id="fraction" type="range" min="0" max="100" step="1" value="0"><output for="fraction" id="pct"></output></div>
<div class="row" id="preset"><button data-q="0">强制错开</button><button data-q="25">独立均匀</button><button data-q="100">总是同时</button></div>
<div class="metrics">
<div><small>同图导致的错认下界</small><b id="floor"></b></div>
<div><small>原合并规则误排率</small><b id="old"></b></div>
<div><small>逐台核验后误排率</small><b id="safe"></b></div>
</div>
<div id="chart" aria-live="polite"></div>
<p class="note" id="axis"></p>
<p class="note">误排率统计正确身份从候选中消失的比例，包含空集。最终排序仍有可能选错。G 和 B 在原合并规则无解时共用 T2 回退。H、K、J 分别是原网络、匹配重训、再加入三次方向差。T、T2 和 E 使用运动模板。独立均匀时两台各从四个窗口中任选，恰好同时的概率为四分之一。</p>
</article><footer id="footer"></footer>
</main>
<script>
"use strict";
const data=__BUNDLE__, by=id=>document.getElementById(id);
let instant=7;
const titles={G:"G 强化动态规划",B:"B 忽略上报",H:"H 原网络",K:"K 匹配重训",J:"J 加方向差",T:"T 融合模板",T2:"T2 分台模板",E:"E 稳健模板"};
function unpack(str){
 const code=atob(str), n=code.length/3, gray=new Uint8Array(19200);
 for(let a=0;a<n;a++)gray[code.charCodeAt(2*a)+256*code.charCodeAt(2*a+1)]=code.charCodeAt(2*n+a);
 return gray;
}
function picture(){
 const eye=Number(by("eye").value);
 by("stamp").textContent="第 "+(instant+1)+" 对　"+data.times[instant]+" 秒";
 const planes=data.frames.map(t=>unpack(t[instant][eye]));
 for(let j=0;j<3;j++){
  const ctx=by("im"+j).getContext("2d"), draw=ctx.createImageData(160,120);
  planes[j].forEach((v,p)=>{draw.data.set([v,v,v,255],4*p)});
  ctx.putImageData(draw,0,0);
  const y=j?data.truth[j]:"0 和 1";
  by("c"+j).textContent="真值 "+y+"　"+["H","K","J"].map((k,q)=>k+" 选 "+data.forced[j][q]).join("　");
 }
 const different=planes[1].reduce((n,v,k)=>n+Number(v!==planes[2][k]),0);
 if(different!==data.delta[instant][eye])throw Error("Pixel mismatch");
 by("counts").textContent="错开后，两个世界在本帧有 "+different+" 个灰度值不同的像素，共 19,200 个像素。";
 Array.from(by("tabs").children).forEach((btn,k)=>btn.setAttribute("aria-pressed",String(instant===k)));
}
function chart(){
 const q=Number(by("fraction").value)/100, arm=by("arm").value, clock=by("clock").value;
 by("pct").textContent=Math.round(100*q)+"%";
 for(const b of by("preset").children)b.setAttribute("aria-pressed",String(Number(b.dataset.q)===Math.round(q*100)));
 const percent=n=>n.toFixed(3)+"%";
 const rates={};
 for(const method of Object.keys(titles)){
  const value=(p,k)=>{const row=data.rows.find(a=>a[0]===arm&&a[1]===p&&a[2]===clock&&a[3]===method);return row[k]/row[5]};
  const estimate=k=>q*value("S",k)+(1-q)*value("A",k);
  rates[method]=5*estimate(4);
  if(method==="H"){
   by("floor").textContent=percent(100*estimate(6));
   by("old").textContent=percent(100*estimate(7));
   by("safe").textContent=percent(100*estimate(8));
  }
 }
 const ceiling=Math.max(30,5*Math.ceil(Math.max(...Object.values(rates))/5));
 by("axis").textContent="横条从 0 到 "+ceiling+"%，越短表示错认越少。原始组数固定，混合比例并非现场频率。";
 by("chart").replaceChildren();
 for(const [code,title] of Object.entries(titles)){
  const row=document.createElement("div");row.className="item";
  const label=document.createElement("span");label.textContent=title;
  const track=document.createElement("div");track.className="track";
  const line=document.createElement("div");line.className="fill"+(["H","K","J"].includes(code)?" test":(["T","T2","E"].includes(code)?" physical":""));
  line.style.width=100*rates[code]/ceiling+"%";track.append(line);
  const val=document.createElement("span");val.className="num";val.textContent=percent(rates[code]);
  row.append(label,track,val);by("chart").append(row);
 }
}
data.times.forEach((t,k)=>{const b=document.createElement("button");b.textContent=t+" s";
 b.addEventListener("click",()=>{instant=k;picture()});by("tabs").append(b)});
for(const btn of by("preset").children)btn.addEventListener("click",()=>{by("fraction").value=btn.dataset.q;chart()});
by("eye").addEventListener("change",picture);
for(const id of ["fraction","arm","clock"])by(id).addEventListener("input",chart);
by("scenario").textContent="组 "+data.seed+" · 拟态错检 · 晚分叉 · U 选择 014。切换时刻和相机可逐帧核对。";
by("footer").textContent="仅用于仿真复核，不作设备放行依据。数据清单 SHA-256　"+data.source;
picture();chart();
</script></body></html>
"""


def main(lock):
    data = build(lock)
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    assert '<' not in payload
    page = DOCUMENT.replace('__BUNDLE__', payload).encode('utf8')
    dest = HERE/'evidence.html'
    if not dest.exists():
        with dest.open('xb') as f:
            f.write(page)
    assert dest.read_bytes() == page
    print('DUAL_EVIDENCE', data['truth'], data['forced'], data['delta'][7], len(page))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    main(ap.parse_args().lock)
