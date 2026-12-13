export const $ = id => document.getElementById(id);
export function el(tag, value='', cls='') { const node=document.createElement(tag);node.textContent=String(value??'');node.className=cls;return node; }
export function link(label, href, download=false) {const a=el('a',label);a.href=href;if(download)a.download='';return a;}
export function button(label, fn, cls='') {const b=el('button',label,cls);b.type='button';b.addEventListener('click',guard(fn));return b;}
export function notice(message,error=false) {const region=document.querySelector('dialog[open] #reviewFeedback')||$('workspaceMessage')||$('message')||$('toastRegion');if(!region){console.error(message);return;}const n=el('div',message,error?'notice error':'notice');n.setAttribute('role',error?'alert':'status');region.replaceChildren(n);}
const pendingActions=new WeakSet();
export function guard(fn) {return async event=>{const node=['click','submit'].includes(event?.type)?event.currentTarget:null;if(node&&pendingActions.has(node)){event.preventDefault();return;}if(node){pendingActions.add(node);node.setAttribute('aria-busy','true');}try{return await fn(event);}catch(error){notice(error.message,true);}finally{if(node){pendingActions.delete(node);node.removeAttribute('aria-busy');}}};}
export function safeReturnPath(value,origin) {const fallback='/workspace/';if(typeof value!=='string'||!value.startsWith('/')||value.startsWith('//')||value.includes('\\')||/[\u0000-\u0020\u007f]/.test(value))return fallback;try{const target=new URL(value,origin);if(target.origin!==origin||/^\/login\/?$/.test(target.pathname))return fallback;return target.pathname+target.search+target.hash;}catch{return fallback;}}
export function loginRedirect() {location.assign('/login/?next='+encodeURIComponent(location.pathname+location.search+location.hash));}
export async function response(path, options={}) {const r=await fetch(path,{...options,headers:{'Content-Type':'application/json',...(options.headers||{})},signal:options.signal||AbortSignal.timeout(45000)});if(r.status===401){loginRedirect();throw new Error('会话已过期，请重新登录');}if(!r.ok){const data=await r.json().catch(()=>({}));throw new Error(data.error||`HTTP ${r.status}`);}return r;}
export async function api(path,body,options={}) {const r=await response(path,{...(body===undefined?{}:{method:'POST',body:JSON.stringify(body)}),...options});return r.json();}
export function download(data,name,kind='application/json') {const blob=data instanceof Blob?data:new Blob([typeof data==='string'?data:JSON.stringify(data,null,2)],{type:kind});const href=URL.createObjectURL(blob);const a=link(name,href,true);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(href),10000);}
export async function exportFile(path,body,name){const r=await response(path,{method:'POST',body:JSON.stringify(body)});download(await r.blob(),name);}
export async function readFile(input,limit=2097152) {const file=input.files?.[0];if(!file)throw new Error('请先选择文件');if(file.size>limit)throw new Error(`文件不能超过 ${limit/1048576} MiB`);return JSON.parse(await file.text());}
export function pretty(value){return JSON.stringify(value,null,2);}
export function numeric(n,digits=2){return n!==null&&n!==undefined&&typeof n!=='boolean'&&String(n).trim()!==''&&Number.isFinite(Number(n))?Number(n).toFixed(digits):'—';}
export function applyPermissions(root=document){const role=window.consoleIdentity?.role;if(!role)return;const roles={operate:['admin','operator'],review:['admin','reviewer'],admin:['admin']};for(const node of root.querySelectorAll('[data-permission]')){const allowed=roles[node.dataset.permission]?.includes(role);node.toggleAttribute('data-permission-denied',!allowed);}}
export function busyButton(node,fn){return async()=>{if(node.disabled)return;node.disabled=true;try{return await fn();}finally{node.disabled=false;}};}

// Synchronous UI surfaces (native confirm/prompt and canvas) use the same catalog.
export function uiText(value){return globalThis.ConsolePreferences?.translate(value)??String(value??'');}
export function raw(node){node.setAttribute('translate','no');return node;}

export function help(node,description){node.setAttribute('data-help',description);return node;}
