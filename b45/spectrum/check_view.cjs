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
for(const k of ['optic','W','L','rig','law','cam','gain']){
 ids[k].value=page.split('id="'+k+'">')[1].match(/option value="([^"]+)"/)[1];
}
const vmc=vm.createContext({document:{getElementById:k=>ids[k]},atob:s=>Buffer.from(s,'base64').toString('latin1')});
vm.runInContext(page.split('<script>')[1].split('</script>')[0],vmc);
let matched=0,touch=0;
for(const row of csv('timing')){
 if(row.split!=='release')continue;
 const key=row.optic+row.field+row.state+row.sensor;
 if(row.sensor==='U'){
  assert.deepEqual(db.table[key],[+row.missed,+row.timing_trials]);
 }else{
  if(row.decoder!=='one_guard_dp'||!db.options[row.sensor].includes(row.clock))continue;
  assert.deepEqual(db.table[key+row.clock],[+row.wrong,+row.identities,+row.missed,+row.informative_window_wrong]);
 }
 matched++;
}
assert.equal(matched,288);
const first=csv('groups').filter(r=>+r.seed===db.seed);
assert.equal(first.length,24);
for(const row of first){
 assert.equal(row.release,'1');
 const entry=db.cases[row.law+row.field+row.state];
 assert.equal(entry.target,row.target);
 assert.equal(entry.adverse,+row.adverse);
 for(const a of 'WL')for(const k of db.options[a]){
  assert.deepEqual(entry.choice[a+k],[row[a+'_'+k],+row['errors_'+a+'_'+k]]);
 }
}
for(const x of csv('orientation')){
 if(x.split!=='release'||x.law!=='all'||x.adverse_views==='all')continue;
 assert.deepEqual(db.direction[x.optic+x.field+x.adverse_views],
  [+x.missed,+x.timing_trials,+x.wrong,+x.identities]);
}
for(const opt of ['FD','T'])for(const f of 'GRT')for(const rig of 'CJ')
for(const w of db.options.W)for(const y of db.options.L){
 ids.optic.value=opt;ids.rig.value=rig;ids.W.value=w;ids.L.value=y;
 ids[f].onclick();
 assert.equal(ids[f]['aria-pressed'],'true');
 for(const a of 'WL'){
  const key=opt+f+rig+a+ids[a].value;
  const [e,n,t,q]=db.table[key],name=a.toLowerCase();
  assert.equal(t+q,e);assert.equal(n,3456);
  assert.equal(ids[name+'Pct'].textContent,(100*e/n).toFixed(2)+'%');
  assert.equal(ids[name+'N'].textContent,e+' / '+n+' 次');
  assert.equal(ids[name+'Miss'].style.width,100*t/n+'%');
  assert.equal(ids[name+'Late'].style.width,100*q/n+'%');
 }
 for(let j=0;j<3;j++){
  const [m,n]=db.direction[opt+f+j];
  assert.equal(ids['n'+j].textContent,n?(100*m/n).toFixed(2)+'% · '+m+'/'+n:'无观测');
 }
 touch++;
}
assert.equal(touch,648);
let images=0;
for(const [key,x] of Object.entries(db.images)){
 const law=key.slice(0,-3),[f,rig,cam]=key.slice(-3);
 ids.cam.value=cam;ids.optic.value=law.endsWith('T')?'T':'FD';ids.law.value=law[0];
 ids.rig.value=rig;
 ids[f].onclick();
 for(const k of 'WLU'){
  const id='raw'+k;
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
   const v=ids.rawL.rgb[j]-ids.rawU.rgb[j];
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
}
assert.equal(images,144);
console.log(touch,'controller comparisons,',matched,'table cells,',images,'images, four gain settings and all direction strata verified.');
