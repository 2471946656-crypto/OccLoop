// Run the embedded JavaScript and independently reconcile every control with the published tables.
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const read=k=>fs.readFileSync(__dirname+'/'+k,'utf8');
const csv=k=>{
 const [header,...rows]=read(k+'.csv').trim().split(/\r?\n/).map(x=>x.split(','));
 return rows.map(row=>Object.fromEntries(header.map((v,i)=>[v,row[i]])));
};
const page=read('view.html');
const raw=page.match(/id="repo"[^>]*>([^<]*)<\/script>/)[1];
const db=JSON.parse(raw);
const fixture=()=>({
 style:{},textContent:'',value:'',className:'',setAttribute(k,v){this[k]=v},
 getContext(){return {
  createImageData(w,h){return {data:new Uint8ClampedArray(4*w*h)}},
  putImageData:d=>{this.rgb=d.data}
 }}
});
const ids=Object.fromEntries([...page.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],fixture()]));
ids.repo.textContent=raw;
for(const k of ['optic','W','M','rule','law','cam','gain']){
 ids[k].value=page.split('id="'+k+'">')[1].match(/option value="([^"]+)"/)[1];
}
ids.slider.value='3';
const vmc=vm.createContext({document:{getElementById:k=>ids[k]},atob:s=>Buffer.from(s,'base64').toString('latin1')});
vm.runInContext(page.split('<script>')[1].split('</script>')[0],vmc);
const timing=csv('timing');
const first=csv('groups').filter(r=>+r.seed===db.seed);
assert.equal(first.length,16);
assert.ok(first.every(r=>+r.released===1));
let matched=0,touch=0;
for(const r of timing){
 const a=r.exposure;
 if(r.split!=='release'||!['all','C','S','J','R'].includes(r.state)||!db.heads[a].includes(r.clock))continue;
 assert.deepEqual(db.counts[[r.optic,r.state,a,r.clock,r.decoder].join('/')],
                  [+r.identities,+r.wrong,+r.missed,+r.informative_window_wrong]);
 matched++;
}
assert.equal(matched,360);
for(const optic of ['FD','T'])for(const state of 'CSJR')for(const w of db.heads.W)
for(const m of db.heads.M)for(const rule of db.decoders){
 ids.optic.value=optic;ids.W.value=w;ids.M.value=m;ids.rule.value=rule;
 ids[state].onclick();
 for(const s of 'CSJR')assert.equal(ids[s]['aria-pressed'],String(s===state));
 for(const a of ['W','M']){
  const head=ids[a].value;
  const [n,e,t,q]=db.counts[[optic,state,a,head,rule].join('/')];
  const name=a.toLowerCase();
  assert.equal(ids[name+'Pct'].textContent,(100*e/n).toFixed(2)+'%');
  assert.equal(ids[name+'N'].textContent,e+' / '+n+' 次');
  assert.ok(ids[name+'Text'].textContent.includes('错认 '+q+' 次'));
  assert.equal(t+q,e);
  assert.equal(n,3168);
 }
 touch++;
}
assert.equal(touch,840);
for(const row of first){
 const e=db.examples[row.law+row.state+'M'];
 for(const a of ['W','M']){
  const one=db.examples[row.law+row.state+a];
  db.heads[a].forEach((k,i)=>{
   assert.equal('NAB'[one.clock[i]],row[a+'_'+k+'_clock']);
   assert.equal(one.errors[i][0],+row[a+'_'+k+'_wrong_dp']);
  });
 }
 assert.equal(e.errors[0][1],+row.M_main_pair);
 assert.equal(e.errors[0][2],+row.M_main_blind);
}
let images=0;
for(const [key,x] of Object.entries(db.images)){
 const [law,rig,cam]=key.split('/');
 ids.cam.value=cam;ids.optic.value=law.endsWith('T')?'T':'FD';ids.law.value=law[0];
 ids[rig==='1'?'S':'R'].onclick();
 for(const [k,id] of [['W','whole'],['M','mosaic'],['U','uniform']]){
  const pixels=Buffer.from(x[k],'base64'),y=ids[id].rgb;
  assert.equal(y.length,6400);
  let count=0;
  for(let j=0;j<y.length;j+=4){
   assert.equal(y[j],y[j+1]);assert.equal(y[j],y[j+2]);assert.equal(y[j+3],255);
   if(y[j])count++;
  }
  assert.equal(count*3,pixels.length);
  for(let i=0;i<pixels.length;i+=3){
   const dx=pixels[i]-x.x,dy=pixels[i+1]-x.y;
   assert.ok(dx>=0&&dx<40&&dy>=0&&dy<40);
   assert.equal(y[4*(40*dy+dx)],pixels[i+2]);
  }
  images++;
 }
 for(const gain of ['8','16','32','64']){
  ids.gain.value=gain;ids.gain.onchange();
  let count=0,peak=0;
  for(let j=0;j<6400;j+=4){
   const v=ids.mosaic.rgb[j]-ids.whole.rgb[j];
   const y=ids.delta.rgb;
   if(v===0)assert.equal(y[j]+y[j+1]+y[j+2],0);
   else{
    assert.ok(v>0?y[j+1]>y[j]:y[j]>y[j+1]);
    count++;peak=Math.max(peak,Math.abs(v));
   }
   assert.equal(y[j+3],255);
  }
  assert.ok(ids.pixels.textContent.startsWith(count+' 个像素'));
  assert.ok(ids.pixels.textContent.endsWith(peak+' / 255'));
 }
 for(let j=-4;j<=4;j++){
  ids.slider.value=String(j);ids.slider.oninput();
  const a=(40+9*j*(1-2*Number(cam))*db.polarity)/3.6;
  assert.ok(ids.dose.textContent.includes('偶数格 '+a.toFixed(2)+'%'));
  assert.equal((ids.bars.innerHTML.match(/class="pair"/g)||[]).length,9);
 }
}
assert.equal(images,48);
console.log(touch,'policy pairs,',matched,'summary rows,',images,'images, crops, deltas and dose steps checked.');
