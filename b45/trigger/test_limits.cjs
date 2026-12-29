'use strict';
const fs=require('node:fs'), path=require('node:path'), vm=require('node:vm'), assert=require('node:assert/strict');
const read=name=>fs.readFileSync(path.join(__dirname,name),'utf-8');
const html=read('limits.html'), code=html.split('<script>')[1].split('</script>')[0];
const api={exports:{}};
vm.runInNewContext(code,{module:api},{timeout:5000});
const {grid,gap,pair,boundary}=api.exports;
const threshold=(Math.PI/2-.24)*1e6/1.7;
assert.equal(boundary(6,100,threshold,0),1500);
assert.equal(boundary(6,100,threshold,1),9000);
assert.equal(boundary(7,100,threshold,1),26500);
const csv=read('tolerances.csv').trim().split(/\r?\n/).slice(1);
assert.equal(csv.length,122);
for(const record of csv){
 const [m,e,d,t,us,rad,old,before]=record.split(',');
 // The last two CSV columns always describe the original six-shot schedule.
 const [x]=pair(6,100,+e);
 const [,y]=pair(+m,100,+e);
 assert.equal(x.us,+old);assert.equal(y.us,+us);
 assert.equal(y.t.map(v=>v/5000).join(' '),t);
 assert.equal(1+Math.floor((122000+2*e)/5000),+d);
 assert.ok(Math.abs(Math.PI/2-.24-1.7*y.us/1e6-rad)<1e-9);
 assert.ok(Math.abs(Math.PI/2-.24-1.7*x.us/1e6-before)<1e-9);
}
function enumerate(t,reach){
 const ways=[0];
 for(let i=1;i<t.length-1;i++){
  let mask=0;
  for(let j=i;j<t.length-1&&t[j]-t[i]<=reach;j++)mask|=1<<j;
  ways.push(mask);
 }
 let best=0;
 for(const a of ways)for(const b of ways){
  let last=0;
  for(let j=1;j<t.length;j++){
   if((a|b)&(1<<j))continue;
   best=Math.max(best,t[j]-t[last]);
   last=j;
  }
 }
 return best;
}
let total=0;
for(let n=3;n<=7;n++)for(let d=65;d<=160;d++)for(let e=0;e<=30000;e+=500){
 const [old,fresh]=pair(n,d,e);
 for(const row of [old,fresh]){
  const t=row.t;
  assert.equal(t.length,n+2);assert.equal(t[0],0);assert.equal(t[n+1],2000000);
  for(let j=1;j<t.length;j++)assert.ok(t[j]-t[j-1]>=25000+2*e);
  assert.equal(row.us,enumerate(t,22000+1000*d+2*e)+2*e);
  total++;
 }
 const delta=1+Math.floor((22000+d*1000+2*e)/5000);
 const opt=Math.ceil((400+(2-n%3)*delta)/(1+Math.floor(n/3)));
 assert.equal(fresh.us,5000*opt+2*e);
}
const ids=Object.fromEntries([...html.matchAll(/\sid="([^"]+)"/g)].map(m=>[m[1],{
 value:'',style:{},data:{},addEventListener(k,f){this[k]=f}, setAttribute(k,v){this.data[k]=v}
}]));
const presets=[...html.matchAll(/data-demo="([^"]+)"/g)].map(s=>({dataset:{demo:s[1]},setAttribute(k,v){this[k]=v},addEventListener(k,x){this[k]=x}}));
const document={getElementById:key=>ids[key],querySelectorAll:()=>presets};
const window={addEventListener(k,f){this[k]=f}};
function load(n,e,d,r,a){
 for(const [k,v] of Object.entries({n,err:e,burst:d,rate:r,angle:a}))ids[k].value=String(v);
}
load(6,8000,100,170,12);
vm.runInNewContext(code,{document,window},{timeout:2000});
assert.equal(ids.now.textContent,'776');
assert.equal(ids.old.textContent,'1266');
for(const size of [270,375,558,830]){
 for(const key of ['before','after','plot'])ids[key].clientWidth=size;
 for(const btn of presets){
  btn.click();
  assert.equal(btn['aria-pressed'],'true');
  assert.equal(presets.filter(v=>v['aria-pressed']==='true').length,1);
  assert.equal(ids.state.className,Number(btn.dataset.demo)>=9?'warn':'');
 }
 for(const k of ['n','err','burst','rate','angle']){
  load(3,30000,160,250,30);ids[k].input();
  assert.ok(presets.every(v=>v['aria-pressed']==='false'));
  load(7,0,65,50,0);ids[k].input();
  assert.equal(ids.state.className,'');
 }
 window.resize();
 for(const k of ['before','after','plot']){
  assert.ok(ids[k].innerHTML.length>150&&!/NaN|Infinity|undefined/.test(ids[k].innerHTML));
  assert.equal(+ids[k].data.viewBox.split(' ')[2],size);
 }
}
console.log(csv.length,'Python rows,',total,'clock pattern checks and offline controls passed.');
