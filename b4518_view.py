"""Build a standalone evidence reader from public paired images. No network dependencies."""
import argparse
from base64 import b64decode
from hashlib import sha256
import json
import numpy as np
from b4518_core import ROOT, digest


def check(data):
    """Confirm raw bytes, differences and chronology before packaging the examples."""
    assert digest(ROOT/'bound.json') == data['manifest']
    assert len(data['cases']) == 6
    for item in data['cases']:
        if item.get('missing'):
            continue
        photos = []
        for frame in item['images']:
            pair = []
            for base64 in frame:
                sparse = b64decode(base64, validate=True)
                count = len(sparse)//3
                index = np.frombuffer(sparse[:count*2], '<u2')
                image = np.zeros(19200, 'u1')
                image[index] = np.frombuffer(sparse[2*count:], 'u1')
                pair.append(image)
            photos.append(np.stack(pair))
        table = np.stack(photos)
        a, b = item['examples']
        assert a['slate'] == item['chosen'] and b['slate'] == item['alternate']
        assert {a['slate'], b['slate']} == {'014', '034'}
        for plan in (a, b):
            assert len(plan['times']) == 9
            assert plan['times'] == sorted(set(plan['times']))
            assert plan['times'][6] == (.75 if plan['slate'] == '014' else 1.25)
            pair = []
            for w in plan['world']:
                raw = table[w['frames']]
                assert sha256(raw.tobytes()).hexdigest() == w['sha256']
                pair.append(raw)
            diff = (pair[0] != pair[1]).sum((1, 2))
            assert plan['difference'] == diff.tolist()
        for x, y in zip(a['world'], b['world'], strict=True):
            ix = [i for i in range(9) if x['frames'][i] != y['frames'][i]]
            assert ix == [6]


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>OccLoop B45.18 · 何时再拍一张</title>
<style>
:root{color-scheme:light dark;--page:#f4f6f6;--ink:#15282c;--dim:#52676b;--line:#c5d3d3;--card:#fff;--accent:#006b60;--tint:#d6f1e9;--warn:#a74719;--warm:#fff1e5}
@media(prefers-color-scheme:dark){:root{--page:#101719;--ink:#e0eeee;--dim:#a1babd;--line:#394f52;--card:#182326;--accent:#8bdecf;--tint:#153f3c;--warn:#ffc49e;--warm:#493329}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1080px,100%);margin:auto;padding:32px 26px 45px}
p,h1,h2,figure{margin:0}
header{display:flex;align-items:end;justify-content:space-between;gap:22px;flex-wrap:wrap;padding-bottom:20px}
h1{font-size:clamp(23px,3.1vw,34px);letter-spacing:-.04em;font-weight:690}
.eyebrow{display:block;color:var(--accent);font:650 12px/1.5 ui-monospace,Consolas,monospace;letter-spacing:.12em;margin-bottom:5px}
.meta{color:var(--dim);font-size:13px}
label,.tag{font-size:13px;color:var(--dim);font-weight:550}
select,button{background:var(--card);color:var(--ink);font:inherit;border:1px solid var(--line);border-radius:7px;min-height:42px;cursor:pointer}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--accent);outline-offset:3px}
button:hover{border-color:var(--accent)}
select{display:block;padding:8px;font-size:15px;max-width:100%;margin-top:5px}
button[aria-pressed=true]{background:var(--tint);border-color:var(--accent);color:var(--accent);font-weight:650}
aside{display:flex;gap:12px;flex-wrap:wrap;align-items:center;justify-content:space-between;border-block:1px solid var(--line);padding:13px 0}
#plans{display:flex;gap:8px;flex-wrap:wrap}
#plans button{padding:9px 15px}
#times{display:grid;grid-template-columns:repeat(9,1fr);gap:6px;padding:16px 0}
#times button{font-size:14px;line-height:1.4;padding:7px 2px;border-radius:6px}
#times button small{font-size:11px;display:block;opacity:.85}
#times .pivot{border-bottom:3px solid var(--accent)}
.inspect{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(256px,1fr);gap:22px;align-items:start}
#plates{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
figure{position:relative;overflow:hidden;border-radius:7px;background:#000}
#lens{display:flex;gap:9px;align-items:center;min-height:35px;font-size:14px;flex-wrap:wrap}
#lens label{display:flex;align-items:center;gap:5px;color:var(--ink)}
#lens input{width:17px;height:17px;accent-color:var(--accent)}
#lens span{margin-left:auto}
#lens input:focus-visible{outline-offset:1px}
figcaption{position:absolute;top:6px;left:8px;color:#f2f5f5;font:12px/1.5 system-ui;text-shadow:0 1px 2px #000;background:#000a;padding:1px 5px;border-radius:3px}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated;background:#000;border-radius:7px}
#detail{display:grid;gap:15px;min-width:0}
.status{padding:18px 20px;border-radius:10px;background:var(--tint);color:var(--accent)}
.status[data-ambiguous=true]{background:var(--warm);color:var(--warn)}
h2{font-size:19px;font-weight:660;line-height:1.4}
.status p{font-size:14px;margin-top:6px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:10px 4px;text-align:left;border-bottom:1px solid var(--line)}
td,thead th:not(:first-child){text-align:right}
th{font-weight:550}thead th{color:var(--dim);font-size:13px}
td[data-wrong=true]{color:var(--warn);font-weight:650}
footer{border-top:1px solid var(--line);margin-top:18px;padding-top:15px;color:var(--dim);font-size:13px}
#case-note{margin-top:9px;font-size:14px}
#case-label{max-width:100%}
#frame-note{padding-top:10px}
@media(max-width:780px){main{padding:20px 15px}header,aside{align-items:stretch;gap:12px}#case-label,select{width:100%}.inspect{grid-template-columns:1fr;gap:14px}#times{grid-template-columns:repeat(5,1fr);gap:5px}#times button{font-size:13px}#plans{width:100%}#plans button{flex:auto;padding:8px 9px}#detail{gap:10px}.status{padding:14px}figcaption{font-size:11px;left:2px;top:2px}}
@media(pointer:coarse){select,button{min-height:44px}}
</style>
</head>
<body>
<main>
<header><div><span class="eyebrow">OCCLOOP &nbsp; / &nbsp; B45.18</span><h1>同一对工件，何时再拍一张？</h1>
<p class="meta">两种可能轨迹 · 出口身份相反 · 每次只拍九对图</p></div>
<label id="case-label">对照样例<select id="example" aria-label="选择仿真样例"></select></label></header>
<aside><div id="plans" aria-label="两种拍摄排程"><button id="actual"></button><button id="other"></button></div>
<div class="meta" id="sample"></div></aside>
<nav id="times" aria-label="查看某个时刻的图像"></nav>
<div class="inspect">
<section>
<div id="lens"><label><input type="checkbox" id="zoom" checked>放大工件区域</label><span id="scale" class="meta"></span></div>
<div id="plates"></div>
<p id="frame-note" class="meta" aria-live="polite"></p>
<p id="case-note"></p>
</section>
<section id="detail">
<div id="status" class="status" aria-live="polite"><h2 id="finding"></h2><p id="why"></p></div>
<table><thead><tr><th>出口判断</th><th>轨迹甲</th><th>轨迹乙</th></tr></thead><tbody id="body"></tbody></table>
<p class="meta">“同序”指入口图左侧工件到达出口图左侧，“换序”指到达右侧。位置以双目投影到工作平面后的左右顺序为准。上报 0 表示被查询的快门按指令执行，1 表示反序。H 和 B 忽略上报。保留两种候选时，强制选择仍有风险。</p>
</section>
</div>
<footer><p>第六对图在 0.375 秒到达。模型用当时已有的六对图决定第七对图的时刻。切换排程仅用于离线比较，运行时看不到另一时刻的图像。</p>
<p id="foot"></p></footer>
</main>
<script>
'use strict';
const data=__DATA__;
const $=id=>document.getElementById(id);
const names={rescue:'选时分开两条轨迹',miss:'选错时刻仍然同图',residual:'图像不同仍然认错'};
const episodes=data.cases.filter(d=>!d.missing);
let item,plan=0,step=6,boxes;
const options=['actual','other'];
for(const v of episodes){
  const opt=document.createElement('option');
  opt.textContent=(v.arm==='R'?'随机错检':'拟态错检')+' / '+names[v.kind];
  $('example').append(opt);
}
const panels=[];
for(const cam of [0,1])for(const world of [0,1]){
  const f=document.createElement('figure'),c=document.createElement('canvas'),label=document.createElement('figcaption');
  label.textContent='轨迹'+(world?'乙':'甲')+' · 相机 '+(cam+1);
  c.width=160;c.height=120;c.setAttribute('role','img');c.setAttribute('aria-label',label.textContent+'，原始仿真灰度像素');
  f.append(c,label);$('plates').append(f);panels.push({c,cam,world});
}
const buttons=[];
for(let i=0;i<9;i++){
  const b=document.createElement('button');
  b.addEventListener('click',()=>{step=i;paint()});
  if(i===6)b.className='pivot';
  $('times').append(b);buttons.push(b);
}
function image(c,encoded){
  const src=atob(encoded),n=src.length/3,ctx=c.getContext('2d'),p=ctx.createImageData(160,120),out=p.data;
  for(let i=3;i<out.length;i+=4)out[i]=255;
  for(let k=0;k<n;k++){
    const pos=4*(src.charCodeAt(k*2)+256*src.charCodeAt(k*2+1));
    out[pos]=out[pos+1]=out[pos+2]=src.charCodeAt(2*n+k);
  }
  ctx.putImageData(p,0,0);
}
function extent(cam){
  let a=160,b=0,c=120,d=0;
  for(const pair of item.images){
    const s=atob(pair[cam]);
    for(let i=0;i<s.length/3;i++){
      const p=s.charCodeAt(2*i)+256*s.charCodeAt(2*i+1),x=p%160,y=Math.floor(p/160);
      a=Math.min(x,a);b=Math.max(x,b);c=Math.min(y,c);d=Math.max(y,d);
    }
  }
  return {x:(a+b+1)/2,y:(c+d+1)/2,size:Math.max((b-a+1+10)/160,(d-c+1+12)/120,.24)};
}
function lens(){
  const scale=$('zoom').checked?Math.max(1,Math.floor(1/Math.max(...boxes.map(v=>v.size)))):1;
  for(const p of panels){
    const b=boxes[p.cam];
    p.c.style.transformOrigin='0 0';
    p.c.style.transform=scale===1?'none':'translate('+(50-100*b.x*scale/160)+'%,'+(50-100*b.y*scale/120)+'%) scale('+scale+')';
  }
  $('scale').textContent=scale===1?'完整原图 · 160 × 120':scale+' 倍 · 两条轨迹共用取景框';
}
$('zoom').addEventListener('change',lens);
function paint(){
  const ex=item.examples[plan],pair=ex.world,delta=ex.difference;
  const changed=delta.filter(x=>x>0).length;
  for(let k=0;k<2;k++){
    const b=$(options[k]);
    b.setAttribute('aria-pressed',k===plan?'true':'false');
    b.textContent=(k===0?'模型选择 ':'换个时刻 ')+item.examples[k].times[6]+' 秒';
  }
  $('sample').textContent='组 '+item.group+' · '+item.law+' / '+item.rig+' · '+item.trigger+' 秒错检 · '+(item.execution?'单次反序':'正常曝光');
  buttons.forEach((b,i)=>{
    const s=document.createElement('small');
    s.textContent=i<4?'历史':i===4?'入口':i===5?'决策':i===6?'可选':i===8?'出口':'共同';
    b.replaceChildren(s,ex.times[i]+' s');
    b.setAttribute('aria-pressed',String(i===step));
  });
  for(const p of panels)image(p.c,item.images[pair[p.world].frames[step]][p.cam]);
  lens();
  $('status').dataset.ambiguous=String(!changed);
  $('finding').textContent=changed?'九对中有 '+changed+' 对图像不同':'九对图像全部相同';
  $('why').textContent=changed?'像素中存在区分两种轨迹的线索。H 在两条轨迹中认对 '+pair.filter(d=>d.H===d.truth).length+' 条。':'两种轨迹的观测和查询状态相同。若两者等可能，强制选择至少错一半。';
  $('frame-note').textContent='第 '+(step+1)+' 对 · '+ex.times[step]+' 秒 · 两台相机合计 '+delta[step].toLocaleString('zh-CN')+' 个像素不同';
  $('case-note').textContent=step===6?'比较两个时刻时，只有这一对图会改变。':'这个时刻在两张排程里相同。第七对图决定此例能看到哪些额外证据。';
  $('body').replaceChildren();
  const asText=t=>t?'换序':'同序';
  for(const [label,f] of [['模拟真值',d=>asText(d.truth)],['新读出 H',d=>asText(d.H)],['动态规划 G · 上报 0',d=>asText(d.G[0])],['动态规划 G · 上报 1',d=>asText(d.G[1])],['忽略上报 B',d=>asText(d.B)],['物理候选',d=>d.mask===3?'两种':asText(d.mask-1)]]){
    const row=document.createElement('tr'),h=document.createElement('th');
    h.textContent=label;h.scope='row';row.append(h);
    for(const d of pair){
      const cell=document.createElement('td'),text=f(d),wrong=label!=='物理候选'&&text!==asText(d.truth);
      cell.dataset.wrong=String(wrong);cell.textContent=text+(wrong?' ×':'');row.append(cell);
    }
    $('body').append(row);
  }
  const missing=data.cases.filter(x=>x.missing).map(d=>(d.arm==='M'?'拟态':'随机')+'的“'+names[d.kind]+'”');
  $('foot').textContent='样例按预定顺序取首个匹配的放行组，只用于解释。灰度像素与归档一致。'+(missing.length?'没有匹配样例的类别为'+missing.join('、')+'。':'');
}
function loadCase(){item=episodes[$('example').selectedIndex];boxes=[extent(0),extent(1)];plan=0;step=6;paint()}
$('example').addEventListener('change',loadCase);
options.forEach((name,i)=>$(name).addEventListener('click',()=>{plan=i;step=6;paint()}));
loadCase();
</script>
</body>
</html>
"""


def main(write):
    data = json.loads((ROOT/'cases.json').read_bytes())
    check(data)
    encoded = json.dumps(data, separators=(',', ':'), ensure_ascii=False)
    assert '<' not in encoded
    b = HTML.replace('__DATA__', encoded).encode()
    target = ROOT/'view.html'
    if write and not target.exists():
        with target.open('xb') as f:
            f.write(b)
    assert b == target.read_bytes()
    print('B4518_VIEW', len(b), sha256(b).hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write', action='store_true')
    main(p.parse_args().write)
