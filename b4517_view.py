"""Build an offline explorer of the eight fixed B45.17 test conditions."""
from hashlib import sha256
import csv,json,sys
from b4517_cloud import ROOT,BOUND,sha


def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def dataset():
    assert sha(ROOT/'bound.json')==BOUND
    tests=read('contrasts')
    changes=read('changes')
    effects=read('effects')
    out={}
    for pop in ['FD','T']:
        for field in 'GTXH':
            def choose(rows):
                return [r for r in rows if r['cohort']==pop and r['field']==field]
            rows=choose(effects)
            data={r['clock']:[int(r[k]) for k in ['missed','errors','effective_1','effective_2']] for r in rows}
            assert len(data)==6
            for missed,total,one,two in data.values():
                assert total==missed+one+two
            pairs={}
            for change in choose(changes):
                name=change['reference']
                if name=='oracle':
                    continue
                trial,=[t for t in choose(tests) if t['ref_clock']==name and t['ref_field']==field
                        and t['clock']=='memory_logit48' and t['unit']=='identity'
                        and t['family'] in ('system','memory','model')]
                assert int(trial['ref_errors'])==data[name][1] and int(trial['errors'])==data['memory_logit48'][1]
                pairs[name]=dict(test=int(trial['test']),p=trial['p'],decision=trial['decision'],
                                 lo=float(trial['lo_pp']),hi=float(trial['hi_pp']),
                                 saved=int(change['rescues']),lost=int(change['harm']),
                                 wins=int(trial['wins']),losses=int(trial['losses']))
            assert len(pairs)==5
            out[pop+field]=dict(count=data,tests=pairs)
    return out


HTML="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>四帧记忆能否减少错认 · OccLoop B45.17</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#15343d;background:#f4f6f3;font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1040px;padding:32px 24px}h1{line-height:1.22;margin:8px 0;font-size:clamp(26px,4vw,42px);letter-spacing:-.035em}
small,.muted{color:#50636a}b,small{font-weight:650}small{letter-spacing:.08em}p{margin:8px 0}
fieldset{padding:0;border:0;margin:0}section{border-radius:14px;background:white;border:1px solid #dce5e0;padding:24px;margin:16px 0}
nav,.stats{display:grid;grid-template-columns:1fr 1.3fr 1.5fr;gap:16px;margin:22px 0 16px}
label{display:block;color:#4d6668;font-size:14px}select{display:block;width:100%;font:inherit;background:white;color:#15343d;
 border:1px solid #a5b9b4;border-radius:7px;padding:10px;margin-top:4px}select:focus{outline:3px solid #4a9f9b}
.row{display:grid;grid-template-columns:180px 1fr 142px;align-items:center;gap:16px;margin:14px 0}
.row span:last-child{text-align:right}i{display:block;background:#ebefee;border-radius:3px;height:15px;overflow:hidden}
i u{display:block;height:100%;border-radius:3px;background:#a1b5b7}.main i u{background:#007972}.ref i u{background:#8651ad}
.main,.ref{font-weight:700}.stats div{border-left:3px solid #97c6b9;padding-left:12px}.stats div b{display:block;font-size:1.48em}
h2{font-size:20px;margin:0 0 8px}.caption{font-size:14px;color:#50636a}#verdict{color:#765000;font-size:21px;font-weight:650}
#verdict.better{color:#00645e}#verdict.worse{color:#9f3b26}
@media(max-width:660px){main{padding:22px 13px}nav,.stats{grid-template-columns:1fr;gap:9px}section{padding:16px}
.row{grid-template-columns:1fr 132px;gap:2px;margin:15px 0}.row i{grid-row:2;grid-column:1 / 3}.stats div b{display:inline;margin-right:10px}body{font-size:15px}}
</style>
<main>
<small>OCCLOOP　/　B45.17　/　V003 双目仿真</small>
<h1>四帧记忆能减少多少次错认？</h1>
<p>固定 864 个放行组。每组包含两种运动和两种相机状态，每个场景有两个出口身份相反的世界。每次使用九对图和一次状态查询，均由同一套强化动态规划判断身份。</p>
<nav aria-label="查看条件">
<label>成像<select id="pop"><option value="FD">常规</option><option value="T">退化</option></select></label>
<label>历史与入口的切向色差<select id="field"><option value="T">T　方向稳定</option><option value="H">H　单镜头反向</option>
<option value="X">X　双镜头反向</option><option value="G">G　无附加切向色差</option></select></label>
<label>比较对象<select id="ref"><option value="current_logit48">不使用色差记忆</option><option value="plug_logit48">四帧直接校正</option>
<option value="memory_fisher48">同读数 Fisher 48</option><option value="balance_between16">白光整幅反向快门</option>
<option value="paired_logit48">分别估计共同方向</option></select></label>
</nav>
<noscript>请启用本地脚本以查看各工况结果。全部原始表格与报告在同目录中。</noscript>
<div aria-live="polite">
<section><h2>强制判断错认次数 / 6,912</h2>
<div id="chart"></div><div class="caption">横条采用固定 0 至 25% 错认率刻度。深绿为主方案，紫色为选定对照。白光对照改变了入口曝光，其他方法使用同图。</div></section>
<section><div id="verdict"></div><div class="stats" id="stats"></div><p id="inference"></p>
<p class="caption">按独立工件组配对，双侧精确符号检验要求 p &lt; 0.05 / 272，且总差、组胜负与重采样区间同向。未决不能说明等效。</p></section>
<section><h2>错误发生在哪一步？</h2><p id="why"></p><p id="why2"></p>
<p class="caption">选时错误按 3,456 次机会计算。选错时两个世界给出完全相同的观测，每对必错一次。选对时刻仍可能错认零、一或两个世界。</p></section>
</div>
<p class="muted">仿真只覆盖两个同形圆盘和设定的色差变化。候选身份保留与强制作答准确率分开评估。完整对照、误排除和其余控制器见同行发布的报告与 CSV。</p>
</main>
<script>
const data=__DATA__;
const get=id=>document.getElementById(id);
const labels={memory_logit48:"四帧联合估计",current_logit48:"无色差记忆",plug_logit48:"四帧直接校正",
memory_fisher48:"同读数 Fisher 48",balance_between16:"白光反向快门",paired_logit48:"分别估计共同方向"};
const model='memory_logit48';
function draw(){
 const key=get('pop').value+get('field').value,ref=get('ref').value;
 const {count,tests}=data[key],r=tests[ref],diff=r.saved-r.lost;
 const signed=x=>(x>0?'+':'')+x;
 const fmt=x=>(x*100/6912).toFixed(2)+'%';
 get('chart').innerHTML=Object.keys(labels).map(k=>{
   const n=count[k][1];
   return '<div class="row '+(k===model?'main':k===ref?'ref':'')+'"><span>'+labels[k]+'</span><i><u style="width:'+n*100/1728+'%"></u></i><span>'+n+' · '+fmt(n)+'</span></div>';
 }).join('');
 const decision={better:'主方案显著减少错认',worse:'主方案显著增加错认',unresolved:'差异未达到预设标准'};
 get('verdict').textContent=decision[r.decision];
 get('verdict').className=r.decision;
 get('stats').innerHTML='<div><b>'+r.saved+'</b>纠正原有错认</div><div><b>'+r.lost+'</b>新增错认</div><div><b>'+signed(diff)+'</b>净减少次数</div>';
 get('inference').textContent='检验 '+r.test+'　组胜 / 负为 '+r.wins+' / '+r.losses+'，p = '+Number(r.p).toPrecision(3)+'。对照错认率减去主方案错认率为 '+signed((diff*100/6912).toFixed(2))+' 个百分点，描述性 95% 区间为 ['+r.lo.toFixed(2)+', '+r.hi.toFixed(2)+']。';
 function why(k){const [bad,total,one,two]=count[k];return labels[k]+'选错 '+bad+' 次。选对后仍有 '+one+' 对错一个、'+two+' 对错两个，共错 '+total+' 次。'}
 get('why').textContent=why(model);
 get('why2').textContent=why(ref);
}
for(const id of ['pop','field','ref'])get(id).addEventListener('change',draw);
draw();
</script>
</html>
"""


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Use assertions and optionally --write')
    data=json.dumps(dataset(),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    assert '<' not in data
    html=HTML.replace('__DATA__',data).encode('utf-8')
    target=ROOT/'view.html'
    if sys.argv[1:] and not target.exists():
        with target.open('xb') as f:
            f.write(html)
    assert target.read_bytes().replace(b'\r\n',b'\n')==html
    print('B4517_VIEW',len(html),sha256(html).hexdigest())


if __name__=='__main__':
    main()
