// No browser, network or UE needed. Run with node <this file>.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'../../frontend/app.js'),'utf8');
const code=source.slice(source.indexOf('function renderLiveMetric('),source.indexOf('async function refresh('));
let now=6000;
const calls=[],revoked=[];
const makeCard=()=>({metric:{textContent:'',classList:{toggle(){}}},image:{},frame:{classList:{add(){}}}});
const overview=makeCard(),fpv=makeCard();
const state={active:{id:'UI_test',status:'collecting'},cards:{overview,Drone1:fpv},etags:new Map(),objectUrls:new Map()};
const context={state,performance:{now:()=>now},$:()=>({hidden:false}),setTimeout:()=>{},AbortSignal:{timeout:()=>null},
  URL:{createObjectURL:()=> 'blob:test',revokeObjectURL:u=>revoked.push(u)},Image:class {decode(){return Promise.resolve();}},
  fetch:async url=>{
    calls.push(url);
    if(url.endsWith('/overview'))return new Promise(()=>{}); // Deliberately stalled channel.
    return {status:200,ok:true,blob:async()=>({}),headers:{get:key=>({'ETag':'"frame1"','X-Native-Width':'1920','X-Native-Height':'1080','X-Simulation-FPS':'50','X-Wall-Capture-FPS':'.5','X-Frame-Age-MS':'100'}[key])}};
  }};
vm.createContext(context);vm.runInContext(code,context);
(async()=>{
  await context.pollImages();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(calls.length,2);
  assert.equal(overview.loading,true);
  assert.equal(fpv.loading,false); // FPV was not blocked by overview.
  assert.equal(fpv.image.src,'blob:test');
  assert.equal(fpv.displays.length,1);
  assert.match(fpv.metric.textContent,/墙钟采集 0.50 FPS/);
  assert.match(fpv.metric.textContent,/仿真采样 50.0 FPS/);
  const received=fpv.live.received;
  now+=6000;context.renderLiveMetric(fpv);
  assert.match(fpv.metric.textContent,/预览 0.0 FPS/);
  assert.match(fpv.metric.textContent,/帧龄 6.1s/);
  context.fetch=async()=>({status:304,ok:false});
  await context.pollImages();await new Promise(resolve=>setImmediate(resolve));
  assert.equal(fpv.displays.length,0); // 304 is not a new frame.
  assert.equal(fpv.live.received,received);
  console.log('PASS: independent channels, actual display FPS, stalled age, 304 exclusion');
})().catch(e=>{console.error(e);process.exitCode=1;});
