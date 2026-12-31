"""B45.17a offline mixture explorer. Reconstruct the graph from the public tables."""
from hashlib import sha256
from fractions import Fraction
import csv
import json
import sys
from b4517a_core import ROOT,digest

LOCK='f0918ef89f8e52d4b3f277eee24db71fabd1e041d6c45ff1a05ccbbae1093a10'
SUMMARY='e6e279cc5997a572aca7b180d871dc42e78a7340b705d405cd166bd2d9472e71'


def build():
    assert digest(ROOT/'bound.json')==LOCK and digest(ROOT/'results.json')==SUMMARY
    results=json.loads((ROOT/'results.json').read_bytes())
    def table(name):
        file=ROOT/(name+'.csv')
        assert digest(file)==results['tables'][name]
        with file.open(encoding='utf8',newline='') as f:
            return list(csv.DictReader(f))
    errors,mix,tests=map(table,['errors','mixture','contrasts'])
    data={}
    for pop in ('FD','FTDT'):
        values={}
        for mode in ('normal','single'):
            block={v['method']:v for v in errors if v['population']==pop and v['mode']==mode}
            n=5760 if mode=='normal' else 23040
            assert set(block)==set('PGLB') and all(int(v['n'])==n for v in block.values())
            rates={k:int(v['expected20'])*(23040//n) for k,v in block.items()}
            rates['P0']=20*int(block['P']['constant0'])*(23040//n)
            values[mode]=rates
        for k in ['P0','G','B','L']:
            r,=[v for v in mix if (v['population'],v['candidate'],v['reference'])==(pop,'P',k)]
            row={}
            for mode in ('normal','single'):
                shift=values[mode][k]-values[mode]['P']
                assert shift==int(r[mode+'_num'])
                test,=[v for v in tests if (v['population'],v['candidate'],v['reference'],v['mode'])
                       ==(pop,'P',k,mode)]
                assert shift==int(test['net20'])*(4 if mode=='normal' else 1)
                row[mode]=dict(sign=test['verdict'],index=int(test['test']))
            a,b=int(r['normal_num']),int(r['single_num'])
            valid=a*b<=0 and a!=b
            assert bool(r['crossing'])==valid
            if valid:
                assert Fraction(a,a-b)==Fraction(r['crossing'])
            row['cross']=float(r['cross_percent']) if valid else None
            values[k]=row
        data[pop]=values
    return data


HTML="""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>OccLoop · 一位快门信息何时有用</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f4ef;color:#162f35;font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(100% - 40px,980px);margin:36px auto}
header{border-top:3px solid #163237;padding-top:15px}
.brand{display:flex;justify-content:space-between;gap:8px;align-items:baseline;font-weight:680;letter-spacing:.06em;font-size:14px}
.brand span:last-child{font-weight:500;letter-spacing:.01em}
h1{font-size:clamp(25px,4vw,39px);letter-spacing:-.035em;line-height:1.27;margin:.68em 0 .28em}
h2{font-size:17px;line-height:1.45;margin:0}
p{margin:6px 0 12px}
.lead,.fine{color:#476069;font-size:14px}
.lead{font-size:16px;max-width:830px}
.box{margin-top:22px;background:#fff;padding:24px 28px;border:1px solid #d9ded9;border-radius:8px}
.grid,.choose,.cap,.key{display:grid;gap:26px;grid-template-columns:1.1fr 1fr}
.choose{grid-template-columns:1fr 1.4fr;gap:18px;margin-bottom:22px}
label{min-width:0;font-weight:600;font-size:14px}
select{width:100%;border:1px solid #aec0c0;color:#163237;background:white;font:inherit;border-radius:5px;padding:9px;margin-top:6px}
.range{display:flex;justify-content:space-between;align-items:baseline}
output{font-size:24px;color:#0d6372;font-weight:650}
input{width:100%;margin:6px 0;accent-color:#0f6c70;cursor:pointer}
input:focus-visible,select:focus-visible,button:focus-visible{outline:3px solid #658cce;outline-offset:4px}
.quick{display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:13px;color:#50646a}
button{border:1px solid #bac9c7;color:#36595c;background:#fff;border-radius:4px;padding:4px 10px;cursor:pointer;font:inherit}
button:hover{background:#e8f0ed}
.grid{margin-top:24px;border-top:1px solid #d9e2df;padding-top:21px;grid-template-columns:minmax(0,1.7fr) minmax(225px,1fr)}
#plot{display:block;width:100%;overflow:visible;font-size:15px;margin-top:12px}
.key{font-size:13px;display:flex;gap:12px;justify-content:space-between}
.side{padding:16px 20px;background:#f4f7f6;border-radius:5px;align-self:start}
.side strong{display:block;font-size:35px;margin:.05em 0;font-weight:650;line-height:1.3;letter-spacing:-.03em}
.good{color:#006358}.bad{color:#a23e24}
dl{font-size:15px;margin:14px 0}
dl div{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin:9px 0}
dd{font-weight:650;margin:0}
#cross{font-size:14px;border-top:1px solid #cdd8d5;margin:0;padding-top:12px}
.cap{grid-template-columns:1fr 1fr;gap:18px;margin-top:14px}
.cap section{border-top:1px solid #b8c9c4;padding-top:10px;font-size:14px}
.cap span{display:block;font-size:17px;font-weight:660;margin:4px 0}
.sep{margin-top:22px}
footer{margin:18px 2px 28px}
footer strong{color:#223f42}
@media(max-width:720px){
 main{width:calc(100% - 26px);margin:18px auto}
 .box{padding:16px}
 .choose,.grid{grid-template-columns:100%;gap:14px}
 .cap{grid-template-columns:100%;gap:10px}
 .lead{font-size:14px}
 .brand{font-size:12px}
 .sep{margin-top:16px}
 .quick{gap:6px}
 #plot{font-size:18px}
}
</style>
</head>
<body>
<main>
<header>
<div class="brand"><span>OCCLOOP　/　B45.17a</span><span>双目遮挡恢复　·　仿真</span></div>
<h1>快门状态能减少错认吗？</h1>
<p class="lead">假设每次查询有 5% 的概率收到错误回复。拖动滑块改变快门实际反序的频率，比较学习解码器 P 和对照的错认率。</p>
</header>
<div class="box">
<div class="choose">
<label>成像条件<select id="pop"><option value="FD">常规成像</option><option value="FTDT">退化成像</option></select></label>
<label>与学习解码器 P 比较<select id="ref"><option value="P0">P0 · 同一解码器固定回复 0</option><option value="G">G · 强化动态规划</option><option value="B">B · 忽略回复的混合策略</option><option value="L">L · 局部方向优先的动态规划</option></select></label>
</div>
<div class="range"><label for="share">发生一次反序的拍摄段占比</label><output id="mix" for="share">0%</output></div>
<input id="share" type="range" min="0" max="100" step=".1" value="0">
<div class="quick">假设占比
<button type="button" value="0">0%</button><button type="button" value="5">5%</button><button type="button" value="25">25%</button><button type="button" value="50">50%</button><button type="button" value="100">100%</button>
</div>
<div class="grid">
<section>
<h2>每千次判断，P 相对对照能少错多少次？</h2>
<svg id="plot" role="img" aria-label="对照减 P 的期望净少错数" viewBox="0 0 520 268"></svg>
<div class="key"><b class="good">正值　P 少错</b><b class="bad">负值　P 多错</b></div>
</section>
<section class="side" aria-live="polite">
<h2 id="effect"></h2><strong id="net"></strong>
<dl><div><dt>P 错认率</dt><dd id="p"></dd></div>
<div><dt id="refname"></dt><dd id="r"></dd></div></dl>
<p id="cross"></p>
</section>
</div>
<h2 class="sep">原试验只对两个端点做了预定检验</h2>
<div class="cap">
<section>全部执行正常 · 5,760 次<span id="a"></span><div id="ac"></div></section>
<section>每段一次反序 · 23,040 次<span id="b"></span><div id="bc"></div></section>
</div>
</div>
<footer class="fine">
<p><strong>读图方法</strong>　每段共九对图和一次查询。反序指后四次拍摄中，两台相机同时将一次曝光的时间权重反过来，四个位置等权。上报出错只会翻转被查询位置的状态位。P0 查询同一位置，始终按正常执行回答，只有 P 对 P0 单独衡量使用这一位的作用。</p>
<p><strong>适用范围</strong>　同一批 720 个放行组反复配对。折算值按两端的错误率加权，未测量现场故障频率。交点只代表样本均值相同，不代表统计显著或可直接部署。端点按 24 项比较统一判定。候选中保留正确身份，不保证强制作答正确。</p>
<p>数据来自 OccLoop B45.17a 的 errors.csv、mixture.csv 和 contrasts.csv。可离线查看。</p>
</footer>
</main>
<script>
'use strict';
const sets=__DATA__;
const el=id=>document.getElementById(id);
const word={better:'P 显著少错',worse:'P 显著多错',unresolved:'差异尚未确定'};
const signed=x=>(x<0?'−':x>0?'+':'')+Math.abs(x).toFixed(2);
const pct=x=>(100*x/460800).toFixed(2)+'%';
function graph(a,b,x){
 const yMax=Math.ceil((Math.max(Math.abs(a),Math.abs(b))+1)/5)*5;
 const top=24,mid=124,bottom=224;
 const u=n=>62+420*n, v=n=>mid-n*100/yMax;
 const val=a+(b-a)*x;
 const line=(x1,y1,x2,y2,c,w,dash='')=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
 const text=(x,y,t,where='middle')=>'<text x="'+x+'" y="'+y+'" fill="#385a61" text-anchor="'+where+'">'+t+'</text>';
 let svg='<title>从全部正常的 '+signed(a)+' 次到每段一次反序的 '+signed(b)+' 次，当前为 '+signed(val)+' 次</title>';
 svg+='<rect x="62" y="24" width="420" height="100" fill="#f0f7f4"/><rect x="62" y="124" width="420" height="100" fill="#fcf3ef"/>';
 for(const [y,s] of [[top,'+'+yMax],[mid,'0'],[bottom,'−'+yMax]]){
  svg+=line(62,y,482,y,y===mid?'#849d9b':'#dce7e4',1)+text(50,y+5,s,'end');
 }
 for(let k=0;k<=4;k++)svg+=text(u(k/4),250,k*25+'%');
 if(a*b<0){
  const t=a/(a-b);
  svg+=line(u(t),top,u(t),bottom,'#826846',1.7,'4 4')+text(u(t),16,(100*t).toFixed(2)+'%');
 }
 svg+=line(62,v(a),482,v(b),'#1a535b',3.4)+line(u(x),top,u(x),bottom,'#233f49',1.7);
 svg+='<circle cx="'+u(x)+'" cy="'+v(val)+'" r="7" fill="'+(val<0?'#a23e24':'#006358')+'" stroke="white" stroke-width="2"/>';
 el('plot').innerHTML=svg;
}
function draw(){
 const pop=el('pop').value,ref=el('ref').value,d=sets[pop],t=d[ref];
 const x=Number(el('share').value)/100;
 const diff=k=>(d[k][ref]-d[k].P)*1000/460800;
 const a=diff('normal'),b=diff('single'),v=(1-x)*a+x*b;
 const rate=k=>pct((1-x)*d.normal[k]+x*d.single[k]);
 el('mix').textContent=(x*100).toFixed(1)+'%';
 el('p').textContent=rate('P');
 el('r').textContent=rate(ref);
 el('refname').textContent=ref+' 错认率';
 el('effect').textContent='P 每千次判断'+(v<0?'多错':v>0?'少错':'与对照持平');
 el('net').textContent=(v!==0&&Math.abs(v)<.005?'不足 0.01':Math.abs(v).toFixed(2))+' 次';
 el('net').className=v<0?'bad':'good';
 el('cross').textContent=t.cross!==null?'两者样本错认率在反序占比约 '+t.cross.toFixed(2)+'% 时相同。':a>0?'在所有混合比例上，P 的样本平均错认率较低。':'在所有混合比例上，P 的样本平均错认率较高。';
 for(const [id,k] of [['a','normal'],['b','single']]){
  el(id).textContent='P '+pct(d[k].P)+'　'+ref+' '+pct(d[k][ref]);
  el(id+'c').textContent=word[t[k].sign]+'　·　检验 '+t[k].index;
 }
 graph(a,b,x);
}
for(const id of ['pop','ref','share'])el(id).addEventListener('input',draw);
for(const btn of document.querySelectorAll('button'))btn.addEventListener('click',()=>{el('share').value=btn.value;draw()});
draw();
</script>
</body>
</html>
"""


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Expect assertions and an optional --write')
    data=json.dumps(build(),separators=(',',':'),allow_nan=False)
    assert '<' not in data
    text=HTML.replace('__DATA__',data).encode()
    file=ROOT/'view.html'
    if sys.argv[1:] and not file.exists():
        with file.open('xb') as f:
            f.write(text)
    assert file.read_bytes()==text
    print('B4517A_VIEW',len(text),sha256(text).hexdigest())


if __name__=='__main__':
    main()
