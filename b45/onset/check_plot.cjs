// Run the embedded page against archived CSV counts without downloading any packages.
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const read=name=>fs.readFileSync(__dirname+'/'+name,'utf8');
const rows=name=>{
 const [header,...data]=read(name).trim().split(/\r?\n/).map(t=>t.split(','));
 return data.map(a=>Object.fromEntries(header.map((v,i)=>[v,a[i]])));
};
const page=read('plot.html');
const encoded=page.match(/id="repo">([^<]*)<\/script>/)[1];
const data=JSON.parse(encoded);
let circles=[];
const ctx=new Proxy({
 clearRect(){circles=[]},
 arc(x,y,r){assert.ok(x>=138&&x<=1036&&y>=32&&y<=930);circles.push([x,y,r])}
},{get:(o,key)=>o[key]||(()=>{})});
const elem=()=>({
 value:'',textContent:'',children:[],style:{},
 append(...n){this.children.push(...n)},replaceChildren(){this.children=[]},
 getContext(){return ctx},getBoundingClientRect(){return {width:1080,height:1080,top:0,left:0}}
});
const e=Object.fromEntries([...page.matchAll(/ id="([^"]+)"/g)].map(m=>[m[1],elem()]));
e.repo.textContent=encoded;
for(const k of ['cohort','method'])e[k].value=page.split('id="'+k+'">')[1].match(/option value="([^"]+)"/)[1];
const sandbox=vm.createContext({document:{getElementById:k=>e[k],createElement:elem},atob:s=>Buffer.from(s,'base64').toString('latin1')});
vm.runInContext(page.split('<script>')[1].split('</script>')[0],sandbox);
const matched=rows('matched.csv'),powers=rows('decoders.csv');
let count=0;
for(const name of data.names)for(const cohort of ['ED','FD','T','EZ','development']){
 e.method.value=name;e.method.onchange();e.cohort.value=cohort;e.cohort.onchange();
 const stage=cohort==='development'?'development':'release';
 const m=matched.find(t=>t.score===name&&t.cohort===stage&&t.population===(stage==='release'?cohort:'ED'));
 const n=Number(m.groups);
 assert.equal(e.n1.textContent,m.late_ranked_above_early+' / '+n+' 组');
 assert.equal(e.n2.textContent,m.both_correct+' / '+n+' 组');
 assert.equal(e.n3.textContent,m.missed_of_2n+' / '+(2*n)+' 次');
 ['both_correct','only_early_correct','only_late_correct','both_wrong'].forEach((k,i)=>{
  assert.equal(e['leg'+i].textContent.split('　')[1],m[k]+' 组');
 });
 assert.equal(circles.length,n+1);
 assert.equal(circles.at(-1)[2],13);
 if(cohort!=='development'){
  const result=powers.find(t=>t.cohort==='release'&&t.population===cohort&&t.clock===name&&t.method==='one_guard_dp');
  const stats=e.risk.children.map(t=>t.children[1].textContent);
  assert.equal(stats[0],(100*m.flat_missed/(2*n)).toFixed(2)+'%');
  assert.equal(stats[1],(100*m.sign_reversed_missed/(2*n)).toFixed(2)+'%');
  assert.equal(stats[4],(100*result.accurate_errors/result.packets).toFixed(2)+'%');
 }else assert.equal(e.risk.children.length,0);
 const id=e.id.textContent;
 e.next.onclick();assert.notEqual(id,e.id.textContent);
 e.plot.onkeydown({key:'ArrowLeft',preventDefault(){}});
 assert.equal(id,e.id.textContent);
 const [x,y]=circles[0];e.plot.onclick({clientX:x,clientY:y});
 assert.ok(e.id.textContent.includes('第 1 /'));
 if(e.example.disabled)assert.equal(Number(m.late_ranked_above_early),Number(m.both_correct));
 else {e.example.onclick();assert.ok(e.explain.textContent.includes('早晚顺序正确'))}
 count++;
}
assert.equal(count,40);
console.log(count,'cohort and method combinations agree with the plotted groups and independent tables.');
