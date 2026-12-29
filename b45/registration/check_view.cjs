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
for(const k of ['optic','head','rule','law','cam','time','zoom','gain']){
 ids[k].value=page.split('id="'+k+'">')[1].match(/option value="([^"]+)"/)[1];
}
const vmc=vm.createContext({document:{getElementById:k=>ids[k]},atob:s=>Buffer.from(s,'base64').toString('latin1')});
vm.runInContext(page.split('<script>')[1].split('</script>')[0],vmc);
const timing=csv('timing');
const first=csv('groups').filter(r=>+r.seed===db.seed);
assert.equal(first.length,16);
assert.ok(first.every(r=>+r.released===1));
let checked=0;
const pct=(x,n)=>(100*x/n).toFixed(2)+'%';
for(const row of timing){
 const {split,optic,state,clock,decoder}=row;
 if(split!=='release'||!db.methods.includes(clock)||state.length!==1)continue;
 ids.optic.value=optic;
 ids.head.value=clock;
 ids.rule.value=decoder;
 ids[state].onclick();
 assert.equal(ids[state]['aria-pressed'],'true');
 assert.equal(ids['v'+state].textContent,pct(+row.wrong,+row.identities));
 assert.equal(ids.miss.textContent,row.missed+' 次');
 assert.equal(ids.other.textContent,row.informative_window_wrong+' 次');
 assert.equal(+row.wrong,+row.missed+(+row.informative_window_wrong));
 const compare=timing.find(r=>r.split===split&&r.optic===optic&&r.state===state&&r.decoder===decoder&&r.clock==='fisher16');
 const gain=+compare.wrong-(+row.wrong);
 assert.equal(ids['d'+state].textContent,gain===0?'与 Fisher 计数相同':(gain>0?'少错 ':'多错 ')+Math.abs(gain)+' 次');
 let aggregate=timing.filter(r=>r.split===split&&r.optic===optic&&r.state==='all'&&r.decoder===decoder&&r.clock===clock)[0];
 assert.ok(ids.aggregate.textContent.includes(pct(+aggregate.wrong,+aggregate.identities)));
 for(const k of ['F','D']){
  ids.law.value=k;
  ids.law.onchange();
  const code=k+(optic==='T'?'T':''),sample=db.examples[code+state];
  const item=first.find(r=>r.law===code&&r.state===state);
  const i=db.methods.indexOf(clock),j=db.decoders.indexOf(decoder);
  if(item[clock+'_clock']){
   assert.equal('NAB'[sample.clock[i]],item[clock+'_clock']);
   assert.equal(sample.errors[i][0],+item[clock+'_wrong_dp']);
  }
  if(clock==='mix'){
   assert.equal(sample.errors[i][1],+item.mix_wrong_pair);
   assert.equal(sample.errors[i][2],+item.mix_wrong_blind);
   assert.ok(Math.abs(+item.p_late-sample.late)<1.e-10);
  }
  assert.ok(ids.selection.textContent.endsWith('共错 '+sample.errors[i][j]+' 次。'));
 }
 ++checked;
}
assert.equal(checked,240);
let frames=0;
ids.zoom.value='full';ids.gain.value='12';
for(const optic of ['FD','T'])for(const law of ['F','D'])for(const cam of ['0','1'])for(let t=0;t<5;++t){
 ids.optic.value=optic;ids.law.value=law;ids.time.value=t.toString();ids.cam.value=cam;
 ids.cam.onchange();
 const pix=[0,1].map(s=>{
  const code=law+(optic==='T'?'T':'');
  const buf=Buffer.from(db.images[[code,s,t,cam].join('/')],'base64');
  assert.ok(buf.length>0&&buf.length%3===0);
  const image=Buffer.alloc(19200);
  for(let j=0;j<buf.length;j+=3)image[160*buf[j+1]+buf[j]]=buf[j+2];
  return image;
 });
 let changed=0;
 for(let i=0;i<19200;++i){
  const [a,b]=[pix[0][i],pix[1][i]];
  assert.equal(ids.img0.rgb[4*i],a);
  assert.equal(ids.img1.rgb[4*i],b);
  assert.equal(ids.diff.rgb[4*i],Math.min(255,12*Math.abs(a-b)));
  changed+=a!==b;
 }
 assert.ok(ids.cap2.textContent.includes(' '+changed+' 个像素变化'));
 for(const state of 'CSJR'){
  ids[state].onclick();
  const active=(t===4?'JS':'SR').includes(state)?1:0;
  assert.ok(ids['cap'+active].textContent.includes('本次使用'));
  assert.ok(!ids['cap'+(1-active)].textContent.includes('本次使用'));
 }
 ids.zoom.value='roi';ids.gain.value='64';ids.zoom.onchange();
 const box=vmc.region(...pix);
 const [l,t0,w,h]=box;
 assert.ok(l>=0&&t0>=0&&l+w<=160&&t0+h<=120&&w/h===4/3&&w<160);
 let n=0;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  let i=(t0+y)*160+l+x,p=(y*w+x)*4;
  assert.equal(ids.img0.rgb[p],pix[0][i]);
  assert.equal(ids.img1.rgb[p],pix[1][i]);
  assert.equal(ids.diff.rgb[p],Math.min(255,64*Math.abs(pix[1][i]-pix[0][i])));
  n+=ids.diff.rgb[p]>0;
 }
 assert.equal(n,changed);
 ids.zoom.value='full';ids.gain.value='12';
 ++frames;
}
assert.equal(frames,40);
console.log(checked,'decoder settings,',frames,'image pairs and all four state mappings checked.');
