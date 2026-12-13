import {api,el,button,applyPermissions,loginRedirect,raw} from '/shared/core.js';
export const sessionReady=(async()=>{
  const auth=await api('/api/auth/status');
  if(auth.enabled&&!auth.identity){loginRedirect();return null;}
  window.consoleIdentity=auth.identity;
  if(auth.enabled){
    const account=el('div','','session-account');
    account.append(raw(el('span',`${auth.identity.username} · ${auth.identity.role}`,'session-identity')),
      button('退出',async()=>{await api('/api/auth/logout',{});loginRedirect();}));
    document.querySelector('header')?.append(account);
  }
  applyPermissions();
  document.dispatchEvent(new CustomEvent('console-session',{detail:auth}));
  return auth;
})().catch(error=>{console.error(error);return null;});
