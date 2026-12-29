'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const html=fs.readFileSync('b45/speed/cases.html','utf8');
const el={};
for(const match of html.matchAll(/ id="([^"]+)"/g)){
 const id=match[1];
 assert(!el[id]);
 el[id]={value:'',children:[],add(x){this.children.push(x)},replaceChildren(){this.children=[]}};
}
el.data.textContent=html.match(/<script type="application\/json" id="data">(.+?)<\/script>/s)[1];
const cases=JSON.parse(el.data.textContent);
const ctx={document:{getElementById:id=>el[id]},Option:class{constructor(label,value){this.label=label;this.value=value}}};
vm.runInNewContext(html.match(/<script>\n([\s\S]*?)<\/script>/)[1],ctx);
assert.equal(el.sample.children.length,47);
let total=0;
for(let [j,r] of cases.entries()){
 el.sample.value=String(j);
 el.sample.onchange();
 assert.equal(el.path.children.length,r.paths.length);
 assert.equal(+el.truth.textContent,r.truth);
 assert.equal(el.parents.textContent,r.parents.join(' / '));
 assert.equal(el.vote.className,j===46?'ok':'warn');
 assert.equal(el.vote.textContent[0],String(r.advice));
 for(let [k,p] of r.paths.entries()){
  el.path.value=String(k);
  el.path.onchange();
  assert.equal(el.skip.textContent,p.times[p.skip]+' 秒');
  assert(el.desc.textContent.includes(p.low.toFixed(3)));
  assert(!/NaN|undefined|Infinity/.test(el.plot.innerHTML));
  assert.equal((el.plot.innerHTML.match(/<circle/g)||[]).length,17);
  assert.equal((el.plot.innerHTML.match(/<polyline/g)||[]).length,2);
  for(let i=0;i<8;i++){
   const t=i+(i>=p.skip?1:0);
   assert(Math.abs(p.fit[t]-p.angle[i])<=p.error[i]+3e-9);
  }
  ++total;
 }
}
el.next.onclick();assert.equal(el.sample.value,'0');
el.correct.onclick();assert.equal(el.sample.value,'46');
el.first.onclick();assert.equal(el.sample.value,'0');
console.log(cases.length,'cases',total,'angular witnesses and control handlers checked');
