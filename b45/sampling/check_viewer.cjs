// Run the actual page script against a minimal DOM. No external dependencies.
'use strict';
const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const read=name=>fs.readFileSync(__dirname+'/'+name,'utf8');
const html=read('viewer.html'), stats=JSON.parse(read('results.json'));
const data=html.match(/<script type="application\/json" id="data">([^<]+)<\/script>/)[1];
const d=JSON.parse(data);
const element=()=>({
 value:'',textContent:'',style:{},children:[],
 add(v){this.children.push(v)}, append(...values){this.children.push(...values)},
 replaceChildren(){this.children=[]},setAttribute(k,v){this[k]=v},
 getContext(){return {
  createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
  putImageData:img=>{this.gray=img.data}
 }}
});
const e=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],element()]));
e.data.textContent=data;
for(const k of ['camera','law','q','scope'])e[k].value=html.split('id="'+k+'">')[1].match(/<option value="([^"]+)"/)[1];
const document={getElementById:id=>e[id],createElement:element};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{
 document,Option:class {constructor(name,i){this.text=name;this.value=String(i)}},
 atob:text=>Buffer.from(text,'base64').toString('latin1')
});
assert.deepEqual(d.controllers,stats.controllers);
assert.equal(e.clock.children.length,15);
assert.equal(e.pixels.textContent,'0');
let n=0,m=0;
for(const [law,s] of Object.entries(d.items)){
 e.law.value=law;e.law.onchange();
 for(const id of ['baseline','move','auto']){
  e[id].onclick();
  assert.equal(e.clock.value,id==='baseline'?'1':id==='auto'?'0':law==='E'?'2':'3');
  if(id==='move')assert.ok(+e.pixels.textContent>0);
 }
 for(const [j,c] of [1,2,3].entries()){
  e.clock.value=String(c);e.clock.onchange();
  assert.equal(e.times.children.length,9);
  const times=d.orders[j];
  assert.equal(+e.pixels.textContent,times.reduce((a,t)=>a+s.delta[t],0));
  for(const [slot,t] of times.entries()){
   e.times.children[slot].onclick();
   assert.equal(e.times.children[slot]['aria-pressed'],'true');
   assert.equal(+e.times.children[slot].textContent,d.times[t]);
   let count=0;
   for(let cam=0;cam<2;cam++){
    e.camera.value=String(cam);e.camera.onchange();
    let delta=0;
    for(let w=0;w<2;w++){
     const raw=Buffer.from(s.gray[(w*11+t)*2+cam],'base64');
     const pixels=new Uint8Array(19200);
     for(let p=0;p<raw.length;p+=3)pixels[raw.readUInt16BE(p)]=raw[p+2];
     const a=e['frame'+w].gray;
     for(let i=0;i<19200;i++){
      const q=4*i;
      assert.ok(a[q]===pixels[i]&&a[q]===a[q+1]&&a[q]===a[q+2]&&a[q+3]===255);
      if(w===1&&a[q]!==e.frame0.gray[q])delta++;
     }
     assert.ok(e['legend'+w].textContent.endsWith('真值 '+s.true[w]+'　模型 '+s.predicted[j][w][0]));
     n++;
    }
    assert.ok(e.note.textContent.includes('有 '+delta+' 个像素'));
    count+=delta;
   }
   assert.equal(count,s.delta[t]);
  }
 }
 for(let i=0;i<15;i++){
  e.clock.value=String(i);e.clock.onchange();
  assert.equal(e.stamp.textContent,d.times[[6,9,10][s.choice[i]]]+' 秒');
 }
}
for(const [scope,a] of Object.entries(stats.scores.release))for(let c=0;c<15;c++)for(const q of [0,5]){
 e.scope.value=scope;e.scope.onchange();e.clock.value=String(c);e.clock.onchange();e.q.value=String(q);e.q.onchange();
 assert.equal(e.bars.children.length,7);
 d.methods.forEach((method,i)=>{
  const [g,b]=a.errors[c][stats.methods.indexOf(method)];
  const expected=((100-q)*g+q*b)/a.packets;
  const row=e.bars.children[i].children;
  assert.equal(row[2].textContent,expected.toFixed(2)+'%');
  assert.equal(row[1].children[0].style.width,expected+'%');m++;
 });
}
assert.equal(n,324);assert.equal(m,1050);
console.log(n,'camera renders and',m,'risk bars agree with the archived data.');
