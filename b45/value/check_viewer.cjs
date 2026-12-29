'use strict';
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const page = fs.readFileSync('b45/value/viewer.html','utf8'), raw=JSON.parse(fs.readFileSync('b45/value/results.json'));
const elements = {};
function node(id) {return {id, value:'', children:[], style:{}, textContent:'', data:{}, add(o){this.children.push(o)}, append(...o){this.children.push(...o)},replaceChildren(){this.children=[]},setAttribute(k,v){this.data[k]=v},addEventListener(k,fn){this[k]=fn}}}
for (let s of page.matchAll(/ id="([^"]+)"/g)){assert(!elements[s[1]]);elements[s[1]]=node(s[1])}
elements.data.textContent=page.match(/<script id="data" type="application\/json">(.+?)<\/script>/s)[1];
elements.mask.value='gate'; elements.rate.value='5';
const buttons = Array.from(page.matchAll(/ data-key="([^"]+)"/g),m=>Object.assign(node('button'),{dataset:{key:m[1]}}));
const d = {document:{getElementById:key=>elements[key],querySelectorAll:()=>buttons,createElement:node},Option:class{constructor(name,k){this.text=name;this.value=k}}};
vm.runInNewContext(page.match(/<script>\n([\s\S]*?)<\/script>/)[1],d);
const block=JSON.parse(elements.data.textContent);
assert.equal(elements.case.children.length,18);
let checks=0;
for(let key in block.rows){
  elements.case.value=key;
  const reference=raw[key] || raw.scores[key[0]].release.flips[key[1]];
  for(let mask in block.cells){
    elements.mask.value=mask;
    for(const [j,q] of raw.q_percent.entries()){
      elements.rate.value=''+q; elements.rate.change();
      assert.equal(elements.list.children.length,6)
      const correct=m=>reference.methods[m].percent[j].toFixed(2)+'%';
      for(const [i,k] of ['d0','d1','a0','a1'].entries())assert.equal(elements[k].textContent,correct(block.cells[mask][i]));
      for(const [i,k] of ['pair','blind','local','guard_dp','gate','static_pair'].entries())assert.equal(elements.list.children[i].children[2].textContent,correct(k));
      ++checks
    }
  }
}
for(const but of buttons){but.click(); assert.equal(but.data['aria-pressed'],'true');assert.equal(elements.case.value,but.dataset.key)}
elements.reset.click();assert.equal(elements.case.value,'primary');assert.equal(elements.mask.value,'gate');assert.equal(elements.rate.value,'5');
console.log(checks,'views verified, including 4 cells and 6 error rates per view,',buttons.length,'presets and reset');
