const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=path.resolve(__dirname,'../..'),source=fs.readFileSync(path.join(root,'frontend/workspace/data-tools.js'),'utf8').split('export function initDiscardTools')[1];
const sample=(id,status='pending_review')=>({id,status,revision:3,notes:'existing notes',reason:'existing reason'});
function harness({role='reviewer',remove=async()=>{}}={}){
  const nodes={},calls=[],removed=[],notices=[];let refreshes=0;
  function $(id){return nodes[id]??={events:{},addEventListener(k,fn){this.events[k]=fn;},fire(k){return this.events[k]?.({target:this});},replaceChildren(...items){this.items=items;},showModal(){this.open=true;},close(){this.open=false;}};}
  const context={window:{consoleIdentity:{role}},$,guard:fn=>fn,el:(tag,text)=>({text}),notice:(...args)=>notices.push(args),api:async(...args)=>{calls.push(args);await remove(...args);}};
  const init=vm.runInNewContext('(function initDiscardTools'+source+')',context);
  const tool=init(id=>removed.push(id),async()=>{refreshes++;});
  function verify(){const box=$('discardVerified');box.checked=true;box.fire('change');}
  return {tool,$,verify,calls,removed,notices,refreshes:()=>refreshes,submit:()=>$('confirmDiscard').fire('click')};
}
test('only explicitly listed pending samples are discarded; frozen list, preserved notes and revisions',async()=>{
  const h=harness(),a=sample('A'),b=sample('B');h.tool.open([a,sample('C','collecting'),sample('D','saved'),b]);
  assert.deepEqual(h.$('discardList').items.map(i=>i.text),['A','B']);assert.match(h.$('discardSummary').textContent,/待丢弃 2 项.*跳过.* 2 项/);
  a.id='X';a.revision=99;await h.submit();assert.equal(h.calls.length,0);h.verify();await h.submit();
  assert.deepEqual(h.removed,['A','B']);assert.equal(h.refreshes(),1);
  for(const [i,[url,body,opt]] of h.calls.entries()){assert.equal(url,'/api/staged/'+h.removed[i]);assert.equal(opt.method,'DELETE');assert.equal(body.revision,3);assert.equal(body.reason,'existing reason');assert.equal(body.notes,'existing notes');assert.equal(body.reviewer_decision,'fail');}
});
test('cancel, empty selection, protected samples and non-review roles never delete',async()=>{
  for(const [role,rows] of [['reviewer',[]],['reviewer',[sample('A','encoding')]],['operator',[sample('A')]],['viewer',[sample('A')]]]){const h=harness({role});h.tool.open(rows);assert.ok(!h.$('discardDialog').open);h.verify();await h.submit();assert.equal(h.calls.length,0);}
  const h=harness();h.tool.open([sample('A')]);h.verify();h.$('cancelDiscard').fire('click');await h.submit();assert.equal(h.calls.length,0);
});
test('partial failure stops the batch and reports only confirmed successes; no duplicate submits',async()=>{
  let resume;const pause=new Promise(r=>resume=r),h=harness({remove:async url=>{await pause;if(url.endsWith('/B'))throw Error('revision conflict');}});
  h.tool.open(['A','B','C'].map(id=>sample(id)));h.verify();h.$('discardReason').value=' optional ';const first=h.submit();await h.submit();assert.equal(h.calls.length,1);resume();await first;
  assert.deepEqual(h.removed,['A']);assert.equal(h.calls.length,2);assert.equal(h.calls[0][1].reason,'optional');assert.equal(h.refreshes(),1);assert.match(h.notices[0][0],/1 项.*B：revision conflict/);assert.equal(h.notices[0][1],true);
});
