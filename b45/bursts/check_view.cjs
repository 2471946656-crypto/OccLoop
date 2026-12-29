'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm'),path=require('node:path');
const base=__dirname;
const html=fs.readFileSync(path.join(base,'view.html'),'utf8');
const data=html.match(/<script id="data" type="application\/json">([\s\S]+?)<\/script>/)[1];
const db=JSON.parse(data);
const state=Object.create(null);
for(const q of html.matchAll(/\bid="([A-Za-z0-9]+)"/g)){
  assert.equal(state[q[1]],undefined);
  const point={value:'',setAttribute(key,v){this[key]=v},getContext(kind){
    assert.equal(kind,'2d');
    return {createImageData:(x,y)=>({data:new Uint8ClampedArray(x*y*4)}),
           putImageData:v=>point.raw=Uint8Array.from(v.data)};
  }};
  state[q[1]]=point;
}
for(const [k,v] of Object.entries({law:'E',optic:'normal',sensor:'W',plan:'even6',step:'4',burst:'100',alpha:'120'}))state[k].value=v;
state.data.textContent=data;
const script=html.match(/<script>([\s\S]+?)<\/script>/)[1];
assert.ok(!/<script\s+src|https?:\/\/|fetch\(|XMLHttpRequest/.test(script));
vm.runInNewContext(script,{document:{getElementById:id=>state[id]},atob:s=>Buffer.from(s,'base64').toString('latin1')});
function checkRuler(){
  const t=db.plans[state.plan.value].filter(v=>v>=0);
  const dur=(+state.burst.value+22)/5;
  let g=0;
  for(let i=0;i<t.length-1;i++)for(let j=i+1;j<t.length;j++){
    let limit=-1,count=0;
    for(const p of t.slice(i+1,j)){
      if(p>limit){limit=p+dur;count++}
    }
    if(count<=2)g=Math.max(g,t[j]-t[i]);
  }
  const ok=1.7*g/200+Number(state.alpha.value)/500<Math.PI/2;
  assert.equal(state.status.className,ok?'pill':'pill warn');
  assert.equal(state.gap.textContent,(g/200).toFixed(3)+' 秒');
  assert.equal((state.ruler.innerHTML.match(/class="pin/g)||[]).length,t.length);
}
let total=0,raw=0,parameters=0;
for(const mode of Object.keys(db.plans)){
  state.plan.value=mode;
  for(let q=0;q<=400;q+=5)for(const a of [0,60,115,120,195,300]){
    state.burst.value=String(q);
    state.alpha.value=String(a);
    state.burst.oninput();checkRuler();parameters++;
  }
}
state.reset.onclick();
assert.equal(state.alpha.value,'120');assert.equal(state.burst.value,'100');
for(const [key,d] of Object.entries(db.choices)){
  const [law,optic,sensor,plan]=key.split('_');
  for(const [n,x] of Object.entries({law,optic,sensor,plan}))state[n].value=x;
  state.law.onchange();checkRuler();
  assert.equal(state.unique.textContent,d.good+' / '+d.n);
  assert.equal(state.lost.textContent,d.lost+' 次');
  assert.equal(state.twins.textContent,d.twins+' 组');
  assert.equal(state.forced.textContent,d.forced.interval_dp+' 次');
  assert.equal(d.n,d.good+d.bad+d.both+d.empty);
  assert.equal(d.lost,d.bad+d.empty);
  let diffs=0;
  for(let k=0;k<9;k++){
    state.step.value=String(k);
    state.step.oninput();
    assert.equal(state.prev.disabled,k===0);assert.equal(state.next.disabled,k===8);
    let mismatch=0;
    for(let cam=0;cam<2;cam++){
      state['cam'+cam].onclick();
      const idx=db.tick.indexOf(db.plans[plan][k]);
      const codes=db.shots[[law,optic,sensor].join('_')][idx];
      for(let side=0;side<2;side++){
        const actual=state['raw'+side].raw;
        const payload=Buffer.from(db.frames[codes[cam+2*side]],'base64');
        const stamp=new Uint8Array(1600);
        for(let i=0;i<payload.length;i+=3)stamp[payload[i]+40*payload[i+1]]=payload[i+2];
        assert.equal(actual.length,6400);
        for(let i=0;i<1600;i++){
          if(stamp[i]!==actual[4*i]||stamp[i]!==actual[4*i+1]||stamp[i]!==actual[4*i+2]||actual[4*i+3]!==255)throw Error('Crop mismatch');
        }
        assert.equal(state['label'+side].textContent.includes('被替换'),!!d.fault[side][k]);
        raw++;
      }
      const a=state.raw0.raw,b=state.raw1.raw;
      for(let r=0;r<6400;r+=4)if(a[r]!==b[r])mismatch++;
    }
    assert.equal(mismatch,d.diff[k]);diffs+=mismatch;
  }
  if(d.twins===864){assert.equal(diffs,0);assert.notEqual(d.true[0],d.true[1]);}
  total++;
}
state.prev.onclick();assert.equal(state.step.value,'7');state.next.onclick();assert.equal(state.step.value,'8');
state.plan.value='even6';state.compare.onclick();assert.equal(state.plan.value,'spread6');state.compare.onclick();assert.equal(state.plan.value,'even6');
assert.equal(total,100);assert.equal(raw,3600);assert.equal(parameters,2430);
console.log(total,'conditions,',raw,'raw image crops and',parameters,'timing configurations verified');
