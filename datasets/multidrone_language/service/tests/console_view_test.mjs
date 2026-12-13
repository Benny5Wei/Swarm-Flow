// Pure frontend regression. No browser network or flight requests are issued.
import assert from 'node:assert/strict';
import test from 'node:test';
import {readFile} from 'node:fs/promises';
const root=new URL('../../frontend/',import.meta.url);
const data=source=>`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`;
const coreUrl=data(await readFile(new URL('shared/core.js',root),'utf8'));
const core=await import(coreUrl);
const load=async name=>import(data((await readFile(new URL(name,root),'utf8')).replaceAll("'/shared/core.js'",JSON.stringify(coreUrl))));
const spatial=await load('shared/spatial.js'),quality=await load('shared/quality.js');

test('missing or nonfinite metrics never become zero',()=>{
  for(const input of [null,undefined,NaN,Infinity,'', ' ',true,false,{}])assert.equal(core.numeric(input),'—');
  assert.equal(core.numeric(0),'0.00');assert.equal(core.numeric(-2.5),'-2.50');
  const facts=Object.fromEntries(quality.qualityFacts({manifest:{quality:{}},trajectory_metrics:{}}));
  assert.equal(facts['最小机间距离（离散 CSV）'],'— m');
  assert.equal(facts['任务执行'],'缺少证据');assert.equal(facts['落地并解除武装'],'缺少证据');
});
test('QA exposes observed collisions and does not conflate obstacle distance with clearance',()=>{
  const facts=Object.fromEntries(quality.qualityFacts({manifest:{quality:{checks:{execution_completed:false,landed_and_disarmed:false},obstacle_avoidance:{collision_detected:{drone:'Drone1'},min_obstacle_distance_m:.4}}},trajectory_metrics:{min_pair_distance_m:2,complete_frames:12}}));
  assert.equal(facts['碰撞事件'],'已记录碰撞');assert.equal(facts['任务执行'],'未完整执行');
  assert.equal(facts['最近观测障碍距离'],'0.40 m');assert.equal(facts['完整原始轨迹时刻'],'12');
});
test('per-drone tracks and sample lookup retain exact timestamps without future interpolation',()=>{
  const rows=[{drone:'Drone1',t:2,p:[2,0,-1]},{drone:'Drone2',t:1,p:[1,3,-1]},
    {drone:'Drone1',t:1,p:[1,0,-1]},{drone:'Drone1',t:0,p:[NaN,0,0]},
    {drone:'__proto__',t:0,p:[0,0,0]}];
  const tracks=spatial.tracksFromRows(rows);assert.equal(Object.getPrototypeOf(tracks),null);
  assert.equal(tracks.Drone1.length,2);assert.equal(tracks.Drone2.length,1);assert.equal(tracks.__proto__.length,1);
  assert.equal(spatial.sampleAt(tracks.Drone1,.5),null);assert.equal(spatial.sampleAt(tracks.Drone1,1.8).t,1);
  assert.equal(spatial.sampleAt(tracks.Drone1,2).t,2);assert.equal(spatial.sampleAt([],9),null);
});
test('NED projections and explicit compiler targets are deterministic',()=>{
  assert.deepEqual(spatial.projectPoint([1,2,-3],'xz'),[1,-3]);assert.deepEqual(spatial.projectPoint([1,2,-3],'xy'),[1,-2]);
  const tracks=spatial.planTracks({request:{spawn_positions_ned_m:[{vehicle_name:'Drone1',x:1,y:2,z:3}]},phases:[{targets:{Drone1:[1,2,-3]}}]});
  assert.deepEqual(tracks.Drone1,[[1,2,3],[1,2,-3]]);
});
test('permission masks never unhide business-hidden saved review controls',()=>{
  const node={hidden:true,dataset:{permission:'review'},toggleAttribute(name,value){this[name]=value;}};
  global.window={consoleIdentity:{role:'reviewer'}};const root={querySelectorAll:()=>[node]};
  core.applyPermissions(root);assert.equal(node.hidden,true);assert.equal(node['data-permission-denied'],false);
  window.consoleIdentity.role='viewer';core.applyPermissions(root);assert.equal(node.hidden,true);assert.equal(node['data-permission-denied'],true);
});
test('shared action guard rejects duplicate clicks while the first promise is in flight',async()=>{
  let calls=0,prevented=0,finish;const node={setAttribute(){},removeAttribute(){}};
  const wrapped=core.guard(async()=>{calls++;await new Promise(resolve=>finish=resolve);});
  const event={type:'click',currentTarget:node,preventDefault(){prevented++;}};
  const first=wrapped(event);await wrapped(event);assert.equal(calls,1);assert.equal(prevented,1);
  finish();await first;const next=wrapped(event);assert.equal(calls,2);finish();await next;
});

test('post-login return links retain same-origin state and reject redirect escapes',()=>{
  const origin='http://127.0.0.1:8765';
  assert.equal(core.safeReturnPath('/workspace/?sample=UI_0123456789abcdef#data',origin),'/workspace/?sample=UI_0123456789abcdef#data');
  assert.equal(core.safeReturnPath('/evaluation/#audit',origin),'/evaluation/#audit');
  for(const value of [null,undefined,'','https://example.invalid','//example.invalid','/\\example.invalid','/\n/example.invalid','/\t/example.invalid','/\r/example.invalid',' /workspace/','/login/','/x/../login'])assert.equal(core.safeReturnPath(value,origin),'/workspace/');
});
