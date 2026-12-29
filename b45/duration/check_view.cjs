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
for(const [k,v] of Object.entries({pair:'JP',optic:'degraded',sensor:'W',plan:'spread6',step:'2',world:'0',jitter:'1',delay:'100'}))state[k].value=v;
state.data.textContent=data;
const script=html.match(/<script>([\s\S]+?)<\/script>/)[1];
assert.ok(!/<script\s+src|https?:\/\/|fetch\(|XMLHttpRequest/.test(script));
vm.runInNewContext(script,{document:{getElementById:id=>state[id]},atob:s=>Buffer.from(s,'base64').toString('latin1')});

function call(id,event){
  state[id][event]();
  for(const o of Object.values(state)){
    if(o===state.data)continue;
    for(const key of ['textContent','innerHTML']){
      if(key in o)assert.ok(!/NaN|Infinity|undefined/.test(o[key]));
    }
  }
}
function set(id,v,type='onchange'){
  state[id].value=String(v);
  call(id,type);
}
function checkButton(key){call(key,'onclick')}
function read(x){return state[x].textContent}
function raster(id,code){
  const v=state[id].raw,bytes=Buffer.from(db.frames[code],'base64');
  assert.equal(v.length,6400);
  let count=0;
  for(let i=0;i<6400;i+=4){
    assert.equal(v[i],v[i+1]);assert.equal(v[i],v[i+2]);assert.equal(v[i+3],255);
    if(v[i])count++;
  }
  assert.equal(bytes.length,3*count);
  for(let j=0;j<bytes.length;j+=3){
    const pos=bytes[j]+40*bytes[j+1];
    assert.equal(v[pos*4],bytes[j+2]);
  }
}
assert.equal(Object.keys(db.choices).length,48);
let images=0,conditions=0,thresholds=0;
const titles=['没有可行身份','仅保持身份','仅交换身份','两种身份均可行'];
for(const pair of ['JP','YZ'])for(const plan of Object.keys(db.plans))for(const optic of ['normal','degraded'])for(const mode of ['C','W']){
  set('pair',pair);set('optic',optic);set('sensor',mode);set('plan',plan);
  const stems=Array.from(pair,k=>[k,optic,mode].join('_'));
  const arm=stems.map(name=>db.choices[name+'_'+plan]);
  const offset=Math.max(...arm[0].clock.map((v,k)=>Math.abs(v-db.plans[plan][k]*5000)));
  assert.equal(state.band.className==='band warn',offset>8000);
  assert.equal(read('band').includes('可达 10 ms'),offset>8000);
  assert.equal(offset,plan==='even6'?0:(pair==='YZ'?10000:8000));
  for(const [i,z] of arm.entries()){
    assert.equal(z.n,1728);assert.equal(z.lost,z.empty+z.bad);assert.equal(z.lost+z.good+z.both,z.n);
    assert.equal(read('good'+i),z.good+' / 1728');
    assert.equal(read('lost'+i),z.lost+' 次');
    assert.equal(read('forced'+i),z.forced.clock_dp+' 次');
    assert.equal(read('dp'+i),z.forced.one_dp+' 次');
    conditions++;
  }
  for(let t=0;t<9;t++){
    set('step',t,'oninput');
    assert.equal(state.prev.disabled,t===0);
    assert.equal(state.next.disabled,t===8);
    const pos=db.tick.indexOf(db.plans[plan][t]);
    const delta=[0,0];
    for(let c=0;c<2;c++){
      checkButton('cam'+c);
      assert.equal(state['cam'+c]['aria-pressed'],'true');
      for(const [i,z] of arm.entries()){
        for(let w=0;w<2;w++){
          const mark=String(i)+w;
          raster('raw'+mark,db.shots[stems[i]][pos][w*2+c]);
          images++;
          const dose=z.use[w][t][c],ms=z.right[w][t]-z.left[w][t];
          assert.ok(ms>=0&&ms<=22000&&dose>=0&&dose<=3520000);
          if(!i)assert.equal(dose,z.fault[w][t]?3520000:0);
          if(i){
            assert.equal(z.use[w][t][0]+z.use[w][t][1],stems[1].endsWith('_W')?
              db.choices[stems[1].slice(0,-1)+'C_'+plan].use[w][t][0]*2:dose*2);
            if(!ms||ms===22000)assert.equal(dose,ms*160);
            if(ms>0&&ms<22000)assert.ok(dose>0&&dose<3520000);
          }
          assert.equal(read('code'+mark),'重合 '+ms/1000+' ms');
        }
        const x=state['raw'+i+'0'].raw,y=state['raw'+i+'1'].raw;
        for(let j=0;j<x.length;j+=4)if(x[j]!==y[j])delta[i]++;
      }
    }
    assert.deepEqual(delta,arm.map(z=>z.diff[t]));
  }
  for(let w=0;w<2;w++)for(let j=0;j<3;j++){
    set('world',w);set('jitter',j);
    for(const cap of [0,1,86.5,87,99.5,100,101.5,102,120,250]){
      set('delay',cap,'oninput');
      for(const [i,z] of arm.entries()){
        const vals=z.required[w][j],u=(vals[0]<=2000*cap?1:0)+(vals[1]<=2000*cap?2:0);
        assert.equal(read('remain'+i),titles[u]);
        if(cap===100)assert.equal(z.sets[w][j],u);
        thresholds++;
      }
    }
  }
  checkButton('reset');assert.equal(read('cap'),'100 ms');assert.equal(state.jitter.value,'1');
  checkButton('prev');assert.equal(state.step.value,'7');
  checkButton('next');assert.equal(state.step.value,'8');
  checkButton('contrast');assert.equal(state.plan.value,plan==='reserve6'?'spread6':'reserve6');
}
assert.equal(conditions,48);assert.equal(images,1728);assert.equal(thresholds,2880);
console.log(conditions,'arms,',images,'raw crops and',thresholds,'time limit decisions checked.');
