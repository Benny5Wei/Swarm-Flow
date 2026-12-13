// DOM-independent checks; fixtures below are tests, never production records.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
let source=await readFile(new URL('../../frontend/evaluation/app.js',import.meta.url),'utf8');
const asModule=s=>`data:text/javascript;base64,${Buffer.from(s).toString('base64')}`;
const core=asModule(await readFile(new URL('../../frontend/shared/core.js',import.meta.url),'utf8'));
const spatial=asModule((await readFile(new URL('../../frontend/shared/spatial.js',import.meta.url),'utf8')).replaceAll("'/shared/core.js'",JSON.stringify(core)));
source=source.replaceAll("'/shared/core.js'",JSON.stringify(core)).replaceAll("'/shared/spatial.js'",JSON.stringify(spatial));
const {centroid,formationAt,summarize,executionSamples}=await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
assert.deepEqual(centroid({Drone1:[2,-3,1],Drone2:[4,3,-1]}),[3,0,0]);
const window={start_s:0,end_s:2,slots:{Drone1:[0,0,0]}};
assert.equal(formationAt({class:'A',audit:{formation_windows:[window]}},1),null);
assert.equal(formationAt({class:'F',audit:{formation_windows:[window]}},1),window);
assert.equal(formationAt({class:'F',audit:{formation_windows:[window]}},2),undefined);
const summary=summarize([{role:'learned',status:'completed',scores:{success:true}},...['failed','timeout','cancelled','interrupted'].map(status=>({role:'learned',status,scores:{success:false}})),{role:'learned',status:'queued'},{role:'teacher',status:'completed',scores:{success:true}}],'learned');
assert.deepEqual(summary,{scheduled:6,finished:5,success:1,failures:4,rate:.2});
assert.deepEqual(executionSamples({initial:{t_s:0},steps:[{raw:[]},{executed:{t_s:.1}}]}),[{t_s:0},{t_s:.1}]);
console.log('evaluation_view_test: 6 assertions passed');
