const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const payload = JSON.parse(fs.readFileSync('web/dist/predictions.json', 'utf8'));
const elements = new Map();
function el(id) {
  if (!elements.has(id)) elements.set(id, {id, value:id.endsWith('filter')?'all':'',hidden:id==='error',innerHTML:'',textContent:'',firstChild:{textContent:''},dataset:{},listeners:{},add(option){},addEventListener(type,fn){this.listeners[type]=fn},setAttribute(){},classList:{toggle(){}},focus(){}});
  return elements.get(id);
}
const tabs = ['matchup','historical'].map(name => Object.assign(el(`${name}-tab`),{dataset:{tab:name}}));
let registered;
let downloadLink;
const context = {
  document:{getElementById:el,querySelectorAll:()=>tabs,querySelector:el,body:{appendChild(link){downloadLink=link}},createElement(tag){return tag==='a'?{href:'',download:'',click(){},remove(){}}:{}},modelContext:{registerTool(tool){registered=tool}}},
  window:{addEventListener(){}},history:{replaceState(){}},location:{hash:''},
  fetch:async()=>({ok:true,json:async()=>payload}), Option:function(text,value){this.text=text;this.value=value},
  Blob,URL:Object.assign(URL,{createObjectURL(){return 'blob:test'},revokeObjectURL(){}}),
  console,AbortController,Map,Set,Date,Promise
};
vm.createContext(context);
vm.runInContext(fs.readFileSync('web/dist/app.js','utf8'),context);
setImmediate(()=>{
  assert.equal(el('error').hidden,true);
  assert.equal(el('content').hidden,false);
  assert.match(el('prediction').innerHTML,/PREDICTED WINNER/);
  assert.match(el('history-rows').innerHTML,/<tr>/);
  assert.match(el('chart').innerHTML,/<svg/);
  const run = code => vm.runInContext(code,context);
  run("selectTab('historical')");
  assert.equal(el('matchup-panel').hidden,true);
  assert.equal(el('historical-panel').hidden,false);
  assert.equal(registered.name,'predict_volleyball_matchup');
  const result = registered.execute({team1:'japan',team2:'brazil'});
  assert.equal(result.winner,payload.matchups.find(m=>m.team1==='japan'&&m.team2==='brazil').winner);
  assert.equal(el('team1').value,'japan');
  assert.equal(el('historical-panel').hidden,true);
  const before = el('prediction').innerHTML;
  assert.throws(()=>registered.execute({team1:'japan',team2:'japan'}),/different/);
  assert.throws(()=>registered.execute({team1:'invalid',team2:'japan'}),/available/);
  assert.equal(el('prediction').innerHTML,before);
  el('team1').value='italy';el('team2').value='italy';
  el('matchup-form').listeners.submit({preventDefault(){}});
  assert.equal(el('form-error').hidden,false);
  assert.equal(el('prediction').innerHTML,before);
  el('team1').value='italy';el('team2').value='poland';
  el('swap').listeners.click();
  assert.equal(el('team1').value,'poland');assert.equal(el('team2').value,'italy');
  el('matchup-form').listeners.submit({preventDefault(){}});
  assert.equal(el('form-error').hidden,true);
  el('next-page').listeners.click();
  assert.match(el('page-info').textContent,/9 to 16/);
  el('team-filter').value='japan';el('result-filter').value='missed';
  el('team-filter').listeners.change();
  el('download-csv').listeners.click();
  assert.equal(downloadLink.download,'vnl-historical-predictions.csv');
  assert.ok(!el('history-rows').innerHTML.includes('✓ Correct'));
  assert.match(el('history-rows').innerHTML,/Japan/);
  el('team-filter').value='nonexistent';el('team-filter').listeners.change();
  assert.match(el('history-rows').innerHTML,/No matches/);
  assert.equal(el('next-page').disabled,true);
  console.log('Passed: data rendering, tabs, prediction, swap, invalid input, filtering, pagination, empty state and mocked WebMCP contract.');
});
