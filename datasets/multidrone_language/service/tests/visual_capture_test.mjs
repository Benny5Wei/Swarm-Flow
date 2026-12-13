// Retired RGB controls must stay removed; historical review consent remains supported.
import assert from 'node:assert/strict';
import fs from 'node:fs';
const source=fs.readFileSync(new URL('../../frontend/visual-capture.js',import.meta.url),'utf8');
const module=await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
assert.deepEqual(Object.keys(module),['visualRetentionRequired']);
assert.doesNotMatch(source,/readVisualCapture|restoreVisualCapture|visualProgressText|readVisualTask|restoreVisualTask|visualEnabled|visualTaskSpec/);
const {visualRetentionRequired}=module;
assert.equal(visualRetentionRequired({capture:{profile:'swarmflow_rgb_visual_v1'}}),true);
for(const request of [null,undefined,{}, {capture:{}}, {capture:{profile:'legacy_rgb'}}, {capture:{profile:'swarmflow_rgbd_visual_v1'}}])assert.equal(visualRetentionRequired(request),false);
const workspace=fs.readFileSync(new URL('../../frontend/workspace/app.js',import.meta.url),'utf8');
assert.match(workspace,/import \{visualRetentionRequired\} from '\/visual-capture.js'/);
assert.match(workspace,/retain_raw_frames:retainRGB/);
const collection=fs.readFileSync(new URL('../../frontend/app.js',import.meta.url),'utf8')+fs.readFileSync(new URL('../../frontend/index.html',import.meta.url),'utf8');
assert.doesNotMatch(collection,/readVisualCapture|restoreVisualCapture|readVisualTask|restoreVisualTask|visualEnabled|visualTaskSpec/);
console.log('PASS: retired RGB controls removed; historical profile-specific raw-RGB review consent preserved');
